"""Quiet reasoning / thinking block widget."""

from __future__ import annotations

from textual.widgets import Static


class ThinkingBlock(Static):
    """Minimal muted italic block displaying model reasoning_content."""

    DEFAULT_CSS = """
    ThinkingBlock {
        width: 1fr;
        height: auto;
        margin: 1 0 0 0;
        padding: 0 2;
        background: transparent;
        color: $text-muted;
        text-style: italic;
    }
    """

    def __init__(self, text: str = "", *, finished: bool = False) -> None:
        super().__init__(text, markup=False)
        self._text = text
        self._finished = finished

    def set_text(self, text: str) -> None:
        self._text = text
        self.update(text)

    def finish(self, duration_s: float | None = None) -> None:
        self._finished = True
