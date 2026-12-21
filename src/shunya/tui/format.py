"""Shared formatting helpers for the shunya TUI."""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

from textual.content import Content


def now_str() -> str:
    return datetime.now().strftime("%H:%M")


def short_cwd(path: Path | None = None) -> str:
    cwd = str(path.resolve()) if path is not None else os.getcwd()
    home = os.path.expanduser("~")
    if cwd == home:
        return "~"
    if cwd.startswith(home + os.sep):
        return "~" + cwd[len(home) :]
    return cwd


def shimmer(text: str, phase: int, highlight_style: str, base_style: str) -> Content:
    """Return text with a quiet moving highlight for the thinking state."""
    window = 3
    span = len(text) + window
    pos = phase % span - window
    parts: list[tuple[str, str]] = []
    for i, ch in enumerate(text):
        style = highlight_style if pos <= i < pos + window else base_style
        parts.append((ch, style))
    return Content.assemble(*parts)


def fmt_elapsed(seconds: float) -> str:
    total = int(seconds)
    if total < 60:
        return f"{total}s"
    return f"{total // 60}m {total % 60}s"


def fmt_elapsed_precise(seconds: float) -> str:
    if seconds < 0.1:
        return "<0.1s"
    if seconds < 60:
        return f"{seconds:.1f}s"
    total = int(seconds)
    return f"{total // 60}m {total % 60}s"


def fmt_tokens(n: int) -> str:
    if n >= 999_500:
        return f"{n / 1_000_000:.1f}".rstrip("0").rstrip(".") + "m"
    if n >= 1_000:
        return f"{n / 1_000:.1f}".rstrip("0").rstrip(".") + "k"
    return str(n)


def context_ratio(used: int, window: int) -> float:
    return min(1.0, used / window) if window > 0 else 0.0


def context_accent(ratio: float) -> str:
    if ratio >= 0.9:
        return "$error"
    if ratio >= 0.7:
        return "$warning"
    return "$primary"


def context_battery(used: int, window: int, width: int = 6) -> Content:
    """Compact block battery gauge for the header."""
    if window <= 0 or used <= 0:
        return Content.assemble(("░" * width, "$shunya-rule"))
    ratio = context_ratio(used, window)
    filled = max(1, min(width, int(round(ratio * width))))
    empty = width - filled
    parts: list[tuple[str, str]] = [("█" * filled, context_accent(ratio))]
    if empty:
        parts.append(("░" * empty, "$shunya-rule"))
    return Content.assemble(*parts)


def context_readout(used: int, window: int) -> Content:
    """Minimal tabular context usage readout."""
    ratio = context_ratio(used, window)
    pct = int(round(ratio * 100))
    if used <= 0:
        return Content.assemble((f"0 / {fmt_tokens(window)}", "$text-muted"))
    return Content.assemble(
        (fmt_tokens(used), "$foreground"),
        (f" / {fmt_tokens(window)}", "$text-muted"),
        (f"  {pct}%", context_accent(ratio)),
    )


def single_line_command(command: str, max_len: int = 88) -> str:
    """Collapse a command into a single truncated line for headers."""
    compact = " ".join(command.strip().splitlines())
    if len(compact) <= max_len:
        return compact
    return compact[: max_len - 1] + "…"


def context_bar(used: int, window: int, width: int = 18) -> Content:
    """Render a minimal monochrome hairline progress bar for context usage."""
    ratio = context_ratio(used, window)
    filled = int(round(ratio * width))
    if used > 0 and filled == 0:
        filled = 1
    empty = max(0, width - filled)
    accent = context_accent(ratio)
    parts: list[tuple[str, str]] = []
    if filled:
        parts.append(("━" * filled, accent))
    if empty:
        parts.append(("─" * empty, "$shunya-rule"))
    return Content.assemble(*parts)
