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
        padding: 0 1;
        background: transparent;
        color: $text-muted;
        text-style: italic;
    }
    """

    def __init__(self, text: str = "") -> None:
        super().__init__(text, markup=False)

    def set_text(self, text: str) -> None:
        self.update(text)
