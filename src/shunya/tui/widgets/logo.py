"""Animated Braille empty-state logo widget derived from assets/logo.svg."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

from textual.app import ComposeResult
from textual.containers import Vertical
from textual.content import Content
from textual.timer import Timer
from textual.widgets import Static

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

COLS = 28
ROWS = 14
FRAME_INTERVAL = 0.1
PHASE_STEP = 0.035

# Miniature 2-cell orbiting crescent matching the shunya mark (0°/90°/180°/270°).
SPINNER_FRAMES: tuple[str, ...] = ("⢾⡱", "⢞⡳", "⢎⡷", "⢮⡵")

# Priority-ordered layer styles (higher index wins when layers share a cell).
_LAYER_STYLES = (
    "$text-muted",      # 1: innermost ring
    "$text-muted",      # 2: inner ring
    "$text-secondary",  # 3: mid ring
    "$foreground",      # 4: outer ring
    "$primary",         # 5: focal dot
)


def _load_logo_geometry() -> tuple[tuple[float, float, float], ...]:
    """Load ring and dot geometry from assets/logo.svg, falling back to constants."""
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

    # Pick 4 evenly spaced rings so each crescent stays distinct at terminal scale.
    if len(rings) > 4:
        indices = (0, len(rings) // 3, (2 * len(rings)) // 3, len(rings) - 1)
        selected = tuple(rings[i] for i in indices)
    else:
        selected = tuple(rings)
    return (*selected, dot)


class ShunyaLogo(Vertical):
    """Centered animated Braille rendering of the shunya mark for empty state."""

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

    def __init__(self, *, id: str | None = None, classes: str | None = None) -> None:
        super().__init__(id=id, classes=classes)
        geometry = _load_logo_geometry()
        rings = geometry[:-1]
        dot = geometry[-1]

        ocx, ocy, orad = rings[0]
        self._origin_x = ocx
        self._origin_y = ocy
        self._pad = 6.0
        self._min_x = ocx - orad - self._pad
        self._max_x = ocx + orad + self._pad
        self._min_y = ocy - orad - self._pad
        self._max_y = ocy + orad + self._pad

        # Store (eccentricity_distance, radius, layer_priority) relative to outer center.
        self._rings = [
            (math.hypot(cx - ocx, cy - ocy), r, len(rings) - idx)
            for idx, (cx, cy, r) in enumerate(rings)
        ]
        self._dot_dist = math.hypot(dot[0] - ocx, dot[1] - ocy)
        self._dot_r = dot[2]

        self._phase = 0.0
        self._timer: Timer | None = None

    def compose(self) -> ComposeResult:
        yield Static("", id="logo-art")

    def on_mount(self) -> None:
        self._render_frame()
        self._timer = self.set_interval(
            FRAME_INTERVAL,
            self._advance,
            pause=self.has_class("hidden"),
        )

    def show(self) -> None:
        self.remove_class("hidden")
        self._render_frame()
        if self._timer is not None:
            self._timer.resume()

    def hide(self) -> None:
        self.add_class("hidden")
        if self._timer is not None:
            self._timer.pause()

    def _advance(self) -> None:
        if self.has_class("hidden"):
            return
        self._phase = (self._phase + PHASE_STEP) % (2.0 * math.pi)
        self._render_frame()

    def _render_frame(self) -> None:
        pw, ph = COLS * 2, ROWS * 4
        span_x = self._max_x - self._min_x
        span_y = self._max_y - self._min_y
        dots = [[0] * pw for _ in range(ph)]
        layers = [[0] * pw for _ in range(ph)]

        cos_t = math.cos(self._phase)
        sin_t = math.sin(self._phase)

        def plot(wx: float, wy: float, layer: int) -> None:
            ix = round((wx - self._min_x) / span_x * (pw - 1))
            iy = round((wy - self._min_y) / span_y * (ph - 1))
            if 0 <= ix < pw and 0 <= iy < ph:
                dots[iy][ix] = 1
                if layer > layers[iy][ix]:
                    layers[iy][ix] = layer

        # Eccentric rings stay tangent inside the outer ring as they glide around it.
        for dist, radius, layer in self._rings:
            cx = self._origin_x + dist * cos_t
            cy = self._origin_y + dist * sin_t
            steps = max(180, int(radius * 3))
            step_angle = (2.0 * math.pi) / steps
            for i in range(steps):
                a = i * step_angle
                plot(cx + radius * math.cos(a), cy + radius * math.sin(a), layer)

        # Focal dot orbits in lockstep inside the innermost ring.
        dot_x = self._origin_x + self._dot_dist * cos_t
        dot_y = self._origin_y + self._dot_dist * sin_t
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

        self.query_one("#logo-art", Static).update(Content.assemble(*parts))
