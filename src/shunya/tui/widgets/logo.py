"""Animated empty-state logo widget derived from assets/logo.svg.

Uses Kitty graphics protocol (Unicode placeholders, U=1) with an all-9-ring
anti-aliased PNG rasterizer on supporting terminals (Kitty, Ghostty), and
falls back to crisp 4-ring Braille everywhere else.
"""

from __future__ import annotations

import base64
import math
import os
import struct
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path

from textual.app import ComposeResult
from textual.containers import Vertical
from textual.content import Content
from textual.timer import Timer
from textual.widgets import Static

from shunya.config import DEFAULT_LOGO

SVG_PATH = Path(__file__).resolve().parents[4] / "assets" / "logo.svg"

# Fallback geometry matching assets/logo.svg when running outside the repo tree.
_FALLBACK_RINGS: tuple[tuple[float, float, float], ...] = (
    (512.125, 512.0, 146.750),
    (515.445, 512.0, 143.430),
    (518.766, 512.0, 140.109),
    (522.086, 512.0, 136.789),
    (525.406, 512.0, 133.469),
    (528.727, 512.0, 130.148),
    (532.047, 512.0, 126.828),
    (535.367, 512.0, 123.508),
    (538.688, 512.0, 120.188),
)
_FALLBACK_DOT: tuple[float, float, float] = (574.3, 512.0, 6.0)

# Sub-pixel Braille dot bit positions: (dx, dy) -> bit mask.
_BRAILLE_BITS = (
    (0, 0, 0x01),
    (0, 1, 0x02),
    (0, 2, 0x04),
    (1, 0, 0x08),
    (1, 1, 0x10),
    (1, 2, 0x20),
    (0, 3, 0x40),
    (1, 3, 0x80),
)

# Official Kitty row/column combining diacritics (first 32 from rowcolumn-diacritics.txt).
_KITTY_PLACEHOLDER = "\U0010eeee"
_KITTY_DIACRITICS: tuple[str, ...] = tuple(
    chr(cp)
    for cp in (
        0x0305, 0x030D, 0x030E, 0x0310, 0x0312, 0x033D, 0x033E, 0x033F,
        0x0346, 0x034A, 0x034B, 0x034C, 0x0350, 0x0351, 0x0352, 0x0357,
        0x035B, 0x0363, 0x0364, 0x0365, 0x0366, 0x0367, 0x0368, 0x0369,
        0x036A, 0x036B, 0x036C, 0x036D, 0x036E, 0x036F, 0x0483, 0x0484,
    )
)
_KITTY_CHUNK_SIZE = 4096
_KITTY_PX_SIZE = 320
_KITTY_IDS: tuple[int, int] = (1, 2)  # Double-buffered IDs to prevent mid-frame tear.

COLS = 28
ROWS = 14
FRAME_INTERVAL = 0.1

# (mode_id, short label, phase_step)
LOGO_MODES: tuple[tuple[str, str, float], ...] = (
    ("orbit", "classic tangent orbit", 0.035),
    ("breath", "breathing eccentricity", 0.09),
    ("wave", "phase-lag ripple", 0.06),
    ("pendulum", "tangent sway", 0.06),
    ("counter", "counter-rotating layers", 0.05),
)
DEFAULT_MODE = DEFAULT_LOGO
_MODE_STEPS = {mode_id: step for mode_id, _, step in LOGO_MODES}

# Miniature 2-cell orbiting crescent matching the shunya mark (0°/90°/180°/270°).
SPINNER_FRAMES: tuple[str, ...] = ("⢾⡱", "⢞⡳", "⢎⡷", "⢮⡵")

# Priority-ordered layer styles for Braille fallback (higher index wins per cell).
_LAYER_STYLES = (
    "$text-muted",      # 1: innermost ring
    "$text-muted",      # 2: inner ring
    "$text-secondary",  # 3: mid ring
    "$foreground",      # 4: outer ring
    "$primary",         # 5: focal dot
)


def supports_kitty_graphics() -> bool:
    """Return True on terminals known to support Kitty Unicode placeholders (U=1)."""
    if os.environ.get("TMUX"):
        return False
    term = os.environ.get("TERM", "").lower()
    if term.startswith("screen"):
        return False
    if os.environ.get("KITTY_WINDOW_ID") or os.environ.get("GHOSTTY_RESOURCES_DIR"):
        return True
    term_program = os.environ.get("TERM_PROGRAM", "").lower()
    if term_program in ("kitty", "ghostty"):
        return True
    return "kitty" in term or "ghostty" in term


def _load_logo_geometry() -> tuple[list[tuple[float, float, float]], tuple[float, float, float]]:
    """Load all ring and dot geometry from assets/logo.svg, falling back to constants."""
    rings: list[tuple[float, float, float]] = []
    dot: tuple[float, float, float] | None = None
    try:
        root = ET.parse(SVG_PATH).getroot()
        ns = {"s": "http://www.w3.org/2000/svg"}
        for el in root.findall("s:circle", ns) or root.findall("circle"):
            cx = float(el.attrib["cx"])
            cy = float(el.attrib["cy"])
            r = float(el.attrib["r"])
            if el.attrib.get("fill", "none") != "none":
                dot = (cx, cy, r)
            else:
                rings.append((cx, cy, r))
    except (OSError, ET.ParseError, KeyError, ValueError):
        rings = list(_FALLBACK_RINGS)
        dot = _FALLBACK_DOT

    if not rings:
        rings = list(_FALLBACK_RINGS)
    if dot is None:
        dot = _FALLBACK_DOT
    return rings, dot


def _parse_hex_rgb(value: str | None, fallback: tuple[int, int, int]) -> tuple[int, int, int]:
    """Parse '#rrggbb' or '#rgb' into an (r, g, b) tuple."""
    if not value:
        return fallback
    raw = value.strip().lstrip("#")
    if len(raw) == 3:
        raw = "".join(ch * 2 for ch in raw)
    if len(raw) != 6:
        return fallback
    try:
        return int(raw[0:2], 16), int(raw[2:4], 16), int(raw[4:6], 16)
    except ValueError:
        return fallback


def _encode_png_rgba(width: int, height: int, rgba: bytes) -> bytes:
    """Encode raw RGBA bytes as a valid PNG using only stdlib struct/zlib."""
    stride = width * 4
    raw_lines = bytearray((stride + 1) * height)
    for y in range(height):
        src = y * stride
        dst = y * (stride + 1)
        raw_lines[dst] = 0  # Filter type 0 (None)
        raw_lines[dst + 1 : dst + 1 + stride] = rgba[src : src + stride]

    def chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    idat = zlib.compress(bytes(raw_lines), level=1)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


def _kitty_transmit_cmd(image_id: int, png_bytes: bytes, cols: int, rows: int) -> str:
    """Build Kitty APC graphics sequence creating a virtual U=1 placement."""
    b64 = base64.b64encode(png_bytes).decode("ascii")
    parts: list[str] = []
    total = len(b64)
    if total == 0:
        return ""
    offset = 0
    first = True
    while offset < total:
        chunk = b64[offset : offset + _KITTY_CHUNK_SIZE]
        offset += _KITTY_CHUNK_SIZE
        more = 1 if offset < total else 0
        if first:
            parts.append(
                f"\x1b_Ga=T,f=100,i={image_id},p=1,U=1,c={cols},r={rows},q=2,m={more};{chunk}\x1b\\"
            )
            first = False
        else:
            parts.append(f"\x1b_Gm={more};{chunk}\x1b\\")
    return "".join(parts)


def _kitty_delete_cmd(*image_ids: int) -> str:
    """Build Kitty APC sequence deleting image IDs and freeing terminal memory."""
    return "".join(f"\x1b_Ga=d,d=I,i={image_id},q=2\x1b\\" for image_id in image_ids)


def _kitty_placeholder(image_id: int, cols: int, rows: int) -> Content:
    """Build a Textual Content grid of Kitty Unicode placeholder cells for image_id."""
    fg = f"#{(image_id >> 16) & 0xFF:02x}{(image_id >> 8) & 0xFF:02x}{image_id & 0xFF:02x}"
    lines = [
        "".join(
            f"{_KITTY_PLACEHOLDER}{_KITTY_DIACRITICS[r]}{_KITTY_DIACRITICS[c]}"
            for c in range(cols)
        )
        for r in range(rows)
    ]
    return Content.from_markup("") if not lines else Content.assemble(("\n".join(lines), fg))


class ShunyaLogo(Vertical):
    """Centered animated shunya mark (Kitty pixel graphics or Braille fallback)."""

    DEFAULT_CSS = """
    ShunyaLogo {
        width: 100%;
        height: 1fr;
        align: center middle;
        background: transparent;
    }

    ShunyaLogo.hidden {
        display: none;
    }

    ShunyaLogo > #logo-art {
        width: auto;
        height: auto;
        background: transparent;
    }
    """

    def __init__(
        self,
        *,
        mode: str = DEFAULT_MODE,
        id: str | None = None,
        classes: str | None = None,
    ) -> None:
        super().__init__(id=id, classes=classes)
        all_rings, dot = _load_logo_geometry()

        ocx, ocy, orad = all_rings[0]
        self._origin_x = ocx
        self._origin_y = ocy
        self._pad = 6.0
        self._min_x = ocx - orad - self._pad
        self._max_x = ocx + orad + self._pad
        self._min_y = ocy - orad - self._pad
        self._max_y = ocy + orad + self._pad

        # All SVG rings for pixel graphics; 4 evenly spaced rings for crisp Braille.
        self._rings_all = [
            (
                cx - ocx,
                cy - ocy,
                math.hypot(cx - ocx, cy - ocy),
                math.atan2(cy - ocy, cx - ocx),
                r,
                len(all_rings) - idx,
            )
            for idx, (cx, cy, r) in enumerate(all_rings)
        ]
        if len(self._rings_all) > 4:
            indices = (
                0,
                len(self._rings_all) // 3,
                (2 * len(self._rings_all)) // 3,
                len(self._rings_all) - 1,
            )
            self._rings_braille = [
                (dx, dy, dist, base_a, r, 4 - pos)
                for pos, idx in enumerate(indices)
                for dx, dy, dist, base_a, r, _ in (self._rings_all[idx],)
            ]
        else:
            self._rings_braille = list(self._rings_all)

        self._dot_dx = dot[0] - ocx
        self._dot_dy = dot[1] - ocy
        self._dot_dist = math.hypot(self._dot_dx, self._dot_dy)
        self._dot_angle = math.atan2(self._dot_dy, self._dot_dx)
        self._dot_r = dot[2]

        self._mode = mode if mode in _MODE_STEPS else DEFAULT_MODE
        self._phase = 0.0
        self._timer: Timer | None = None
        self._use_kitty = False
        self._kitty_slot = 0

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def uses_kitty_graphics(self) -> bool:
        return self._use_kitty

    def set_mode(self, mode: str) -> None:
        if mode not in _MODE_STEPS:
            raise ValueError(f"Unknown logo mode: {mode!r}")
        self._mode = mode
        self._phase = 0.0
        if self.is_mounted:
            self._render_frame()

    def compose(self) -> ComposeResult:
        yield Static("", id="logo-art")

    def on_mount(self) -> None:
        self._use_kitty = supports_kitty_graphics() and not self.app.is_headless
        self._render_frame()
        self._timer = self.set_interval(
            FRAME_INTERVAL,
            self._advance,
            pause=self.has_class("hidden"),
        )

    def on_unmount(self) -> None:
        if self._use_kitty:
            self._write_raw(_kitty_delete_cmd(*_KITTY_IDS))

    def show(self) -> None:
        self.remove_class("hidden")
        self._render_frame()
        if self._timer is not None:
            self._timer.resume()

    def hide(self) -> None:
        self.add_class("hidden")
        if self._timer is not None:
            self._timer.pause()
        if self._use_kitty:
            self._write_raw(_kitty_delete_cmd(*_KITTY_IDS))

    def _write_raw(self, data: str) -> None:
        driver = getattr(self.app, "_driver", None)
        if driver is not None and data:
            try:
                driver.write(data)
            except Exception:  # noqa: BLE001 - never crash TUI on graphics write
                pass

    def _advance(self) -> None:
        if self.has_class("hidden"):
            return
        self._phase = (self._phase + _MODE_STEPS[self._mode]) % (2.0 * math.pi)
        self._render_frame()

    def _poses(
        self,
        rings: list[tuple[float, float, float, float, float, int]],
    ) -> tuple[list[tuple[float, float, float, int]], tuple[float, float]]:
        """Compute (cx, cy, radius, layer) for each ring and (dot_x, dot_y)."""
        p = self._phase
        ox, oy = self._origin_x, self._origin_y
        rings_out: list[tuple[float, float, float, int]] = []
        n = len(rings)

        if self._mode == "breath":
            ecc = 0.5 + 0.5 * math.cos(p)
            for dx, dy, _, _, r, layer in rings:
                rings_out.append((ox + dx * ecc, oy + dy * ecc, r, layer))
            dot_xy = (ox + self._dot_dx * ecc, oy + self._dot_dy * ecc)
        elif self._mode == "wave":
            for idx, (_, _, dist, base_a, r, layer) in enumerate(rings):
                # Normalize lag across ring count so 4-ring and 9-ring curves match.
                lag = (idx / max(1, n - 1)) * 1.35
                a = base_a + p - lag
                rings_out.append((ox + dist * math.cos(a), oy + dist * math.sin(a), r, layer))
            da = self._dot_angle + p - 1.8
            dot_xy = (ox + self._dot_dist * math.cos(da), oy + self._dot_dist * math.sin(da))
        elif self._mode == "pendulum":
            sway = math.radians(32.0) * math.sin(p)
            ecc = 0.85 + 0.15 * math.cos(p * 2.0)
            for _, _, dist, base_a, r, layer in rings:
                a = base_a + sway
                d = dist * ecc
                rings_out.append((ox + d * math.cos(a), oy + d * math.sin(a), r, layer))
            da = self._dot_angle + sway
            dd = self._dot_dist * ecc
            dot_xy = (ox + dd * math.cos(da), oy + dd * math.sin(da))
        elif self._mode == "counter":
            for idx, (_, _, dist, base_a, r, layer) in enumerate(rings):
                direction = 1.0 if idx % 2 == 0 else -1.0
                a = base_a + direction * p
                d = dist * (0.75 + 0.25 * math.cos(p))
                rings_out.append((ox + d * math.cos(a), oy + d * math.sin(a), r, layer))
            da = self._dot_angle + (1.0 if (n - 1) % 2 else -1.0) * p
            dd = self._dot_dist * (0.75 + 0.25 * math.cos(p))
            dot_xy = (ox + dd * math.cos(da), oy + dd * math.sin(da))
        else:  # "orbit"
            cos_t, sin_t = math.cos(p), math.sin(p)
            for _, _, dist, _, r, layer in rings:
                rings_out.append((ox + dist * cos_t, oy + dist * sin_t, r, layer))
            dot_xy = (ox + self._dot_dist * cos_t, oy + self._dot_dist * sin_t)

        return rings_out, dot_xy

    def _render_kitty_png(self, size: int = _KITTY_PX_SIZE) -> bytes:
        """Rasterize all 9 SVG rings + focal dot to an anti-aliased RGBA PNG."""
        vars_map = self.app.theme_variables if self.is_mounted else {}
        fg_r, fg_g, fg_b = _parse_hex_rgb(vars_map.get("foreground"), (237, 237, 240))
        dot_r_c, dot_g_c, dot_b_c = _parse_hex_rgb(vars_map.get("primary"), (fg_r, fg_g, fg_b))

        span_x = self._max_x - self._min_x
        span_y = self._max_y - self._min_y
        sx = (size - 1) / span_x
        sy = (size - 1) / span_y
        scale = min(sx, sy)

        rings_out, (dot_x, dot_y) = self._poses(self._rings_all)
        buf = bytearray(size * size * 4)

        # Anti-aliased ring thickness matching assets/logo.svg (~1.4 SVG units).
        half_stroke = 0.72
        band = half_stroke + 1.0
        n_rings = max(1, len(rings_out) - 1)

        def blend_pixel(px: int, py: int, r: int, g: int, b: int, alpha: float) -> None:
            if not (0 <= px < size and 0 <= py < size) or alpha <= 0.0:
                return
            a_new = min(1.0, alpha)
            idx = (py * size + px) * 4
            a_old = buf[idx + 3] / 255.0
            a_out = a_new + a_old * (1.0 - a_new)
            if a_out <= 0.0:
                return
            inv = 1.0 / a_out
            buf[idx] = int((r * a_new + buf[idx] * a_old * (1.0 - a_new)) * inv)
            buf[idx + 1] = int((g * a_new + buf[idx + 1] * a_old * (1.0 - a_new)) * inv)
            buf[idx + 2] = int((b * a_new + buf[idx + 2] * a_old * (1.0 - a_new)) * inv)
            buf[idx + 3] = int(a_out * 255.0 + 0.5)

        # Draw inner-to-outer using sparse horizontal/vertical bands for speed.
        sqrt = math.sqrt
        for idx, (wcx, wcy, wrad, _layer) in enumerate(reversed(rings_out)):
            pcx = (wcx - self._min_x) * sx
            pcy = (wcy - self._min_y) * sy
            prad = wrad * scale
            r_in = max(0.0, prad - band)
            r_out = prad + band
            r_in_sq = r_in * r_in
            r_out_sq = r_out * r_out
            # Subtle depth fade: innermost ring slightly quieter, outer ring crispest.
            ring_alpha = 0.48 + 0.52 * (idx / n_rings)

            y_min = max(0, int(pcy - r_out))
            y_max = min(size - 1, int(pcy + r_out) + 1)
            for py in range(y_min, y_max + 1):
                dy = py - pcy
                dy_sq = dy * dy
                if dy_sq > r_out_sq:
                    continue
                x_outer = sqrt(r_out_sq - dy_sq)
                x_inner = sqrt(r_in_sq - dy_sq) if dy_sq < r_in_sq else -1.0
                if x_inner < 0.0:
                    ranges = ((max(0, int(pcx - x_outer)), min(size - 1, int(pcx + x_outer) + 1)),)
                else:
                    ranges = (
                        (max(0, int(pcx - x_outer)), min(size - 1, int(pcx - x_inner) + 1)),
                        (max(0, int(pcx + x_inner)), min(size - 1, int(pcx + x_outer) + 1)),
                    )
                for xs, xe in ranges:
                    for px in range(xs, xe + 1):
                        dx = px - pcx
                        dist = abs(sqrt(dx * dx + dy_sq) - prad)
                        cov = half_stroke + 0.5 - dist
                        if cov > 0.0:
                            blend_pixel(px, py, fg_r, fg_g, fg_b, min(1.0, cov) * ring_alpha)

        # Anti-aliased focal dot matching assets/logo.svg.
        dpcx = (dot_x - self._min_x) * sx
        dpcy = (dot_y - self._min_y) * sy
        dprad = self._dot_r * scale
        dot_edge = dprad + 1.0
        for py in range(max(0, int(dpcy - dot_edge)), min(size - 1, int(dpcy + dot_edge) + 1) + 1):
            dy = py - dpcy
            for px in range(max(0, int(dpcx - dot_edge)), min(size - 1, int(dpcx + dot_edge) + 1) + 1):
                dx = px - dpcx
                dist = sqrt(dx * dx + dy * dy)
                cov = dprad + 0.5 - dist
                if cov > 0.0:
                    blend_pixel(px, py, dot_r_c, dot_g_c, dot_b_c, min(1.0, cov))

        return _encode_png_rgba(size, size, bytes(buf))

    def _render_braille(self) -> Content:
        pw, ph = COLS * 2, ROWS * 4
        span_x = self._max_x - self._min_x
        span_y = self._max_y - self._min_y
        dots = [[0] * pw for _ in range(ph)]
        layers = [[0] * pw for _ in range(ph)]

        rings_out, (dot_x, dot_y) = self._poses(self._rings_braille)

        def plot(wx: float, wy: float, layer: int) -> None:
            ix = round((wx - self._min_x) / span_x * (pw - 1))
            iy = round((wy - self._min_y) / span_y * (ph - 1))
            if 0 <= ix < pw and 0 <= iy < ph:
                dots[iy][ix] = 1
                if layer > layers[iy][ix]:
                    layers[iy][ix] = layer

        for cx, cy, radius, layer in rings_out:
            steps = max(180, int(radius * 3))
            step_angle = (2.0 * math.pi) / steps
            for i in range(steps):
                a = i * step_angle
                plot(cx + radius * math.cos(a), cy + radius * math.sin(a), layer)

        dot_r_sq = (self._dot_r + 2.5) ** 2
        min_px = max(0, int((dot_x - self._dot_r - 3.0 - self._min_x) / span_x * (pw - 1)))
        max_px = min(pw - 1, int((dot_x + self._dot_r + 3.0 - self._min_x) / span_x * (pw - 1)) + 1)
        min_py = max(0, int((dot_y - self._dot_r - 3.0 - self._min_y) / span_y * (ph - 1)))
        max_py = min(ph - 1, int((dot_y + self._dot_r + 3.0 - self._min_y) / span_y * (ph - 1)) + 1)
        for py in range(min_py, max_py + 1):
            wy = self._min_y + py / (ph - 1) * span_y
            dy = wy - dot_y
            for px in range(min_px, max_px + 1):
                wx = self._min_x + px / (pw - 1) * span_x
                dx = wx - dot_x
                if dx * dx + dy * dy <= dot_r_sq:
                    dots[py][px] = 1
                    layers[py][px] = 5

        parts: list[tuple[str, str] | str] = []
        for ry in range(ROWS):
            if ry > 0:
                parts.append("\n")
            run_style = ""
            run_chars: list[str] = []
            for rx in range(COLS):
                mask = 0
                cell_layer = 0
                for dx, dy, bit in _BRAILLE_BITS:
                    py = ry * 4 + dy
                    px = rx * 2 + dx
                    if dots[py][px]:
                        mask |= bit
                        if layers[py][px] > cell_layer:
                            cell_layer = layers[py][px]
                ch = chr(0x2800 + mask)
                style = _LAYER_STYLES[cell_layer - 1] if cell_layer else ""
                if style != run_style:
                    if run_chars:
                        text = "".join(run_chars)
                        parts.append((text, run_style) if run_style else text)
                        run_chars.clear()
                    run_style = style
                run_chars.append(ch)
            if run_chars:
                text = "".join(run_chars)
                parts.append((text, run_style) if run_style else text)
        return Content.assemble(*parts)

    def _render_frame(self) -> None:
        if self._use_kitty:
            new_slot = 1 - self._kitty_slot
            new_id = _KITTY_IDS[new_slot]
            png = self._render_kitty_png()
            # Double-buffer IDs (1 <-> 2) without deleting the previous frame early,
            # so Textual's next repaint swaps atomically with zero blank flash.
            self._write_raw(_kitty_transmit_cmd(new_id, png, COLS, ROWS))
            self.query_one("#logo-art", Static).update(_kitty_placeholder(new_id, COLS, ROWS))
            self._kitty_slot = new_slot
        else:
            self.query_one("#logo-art", Static).update(self._render_braille())


def _run_preview() -> None:
    """Interactive gallery: preview all logo modes with ←/→, space, 1-5, q."""
    from textual.app import App
    from shunya.tui.themes import DEFAULT_THEME

    class LogoPreviewApp(App[None]):
        BINDINGS = [
            ("left", "prev", "Prev"),
            ("right", "next", "Next"),
            ("space", "next", "Next"),
            ("q", "quit", "Quit"),
            ("escape", "quit", "Quit"),
        ]
        CSS = """
        Screen { align: center middle; background: $background; }
        #caption {
            dock: bottom;
            width: 100%;
            height: 2;
            content-align: center middle;
            color: $text-muted;
        }
        """

        def __init__(self) -> None:
            super().__init__()
            self._idx = 0

        def compose(self) -> ComposeResult:
            yield ShunyaLogo(mode=LOGO_MODES[0][0], id="preview")
            yield Static("", id="caption")

        def on_mount(self) -> None:
            self.register_theme(DEFAULT_THEME)
            self.theme = DEFAULT_THEME.name
            self._sync()

        def _sync(self) -> None:
            mode_id, desc, _ = LOGO_MODES[self._idx]
            logo = self.query_one("#preview", ShunyaLogo)
            logo.set_mode(mode_id)
            renderer = "kitty" if logo.uses_kitty_graphics else "braille"
            self.query_one("#caption", Static).update(
                f"{self._idx + 1}/{len(LOGO_MODES)}  {mode_id} — {desc} [{renderer}]   "
                f"(←/→ or 1-{len(LOGO_MODES)} switch · q quit)"
            )

        def action_prev(self) -> None:
            self._idx = (self._idx - 1) % len(LOGO_MODES)
            self._sync()

        def action_next(self) -> None:
            self._idx = (self._idx + 1) % len(LOGO_MODES)
            self._sync()

        def on_key(self, event) -> None:
            if event.character and event.character.isdigit():
                pos = int(event.character) - 1
                if 0 <= pos < len(LOGO_MODES):
                    self._idx = pos
                    self._sync()

    LogoPreviewApp().run()


if __name__ == "__main__":
    _run_preview()
