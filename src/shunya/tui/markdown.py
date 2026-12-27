"""Markdown and fenced code block renderers for shunya."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import suppress

from textual import events
from textual.app import ComposeResult
from textual.containers import Horizontal
from textual.content import Content
from textual.css.query import NoMatches
from textual.highlight import highlight
from textual.timer import Timer
from textual.widgets import Label, Markdown, Static
from textual.widgets._markdown import MarkdownBlock, MarkdownFence

from shunya.tui.themes import ShunyaHighlightTheme

class _CodeCopyButton(Static):
    """Subtle click-to-copy action in a code block header."""

    def __init__(self, code_getter: Callable[[], str]) -> None:
        super().__init__("copy", classes="code-copy")
        self._code_getter = code_getter
        self._reset_timer: Timer | None = None

    def on_click(self, event: events.Click) -> None:
        event.stop()
        self.app.copy_to_clipboard(self._code_getter())
        self.update("copied")
        self.add_class("copied")
        if self._reset_timer is not None:
            self._reset_timer.stop()
        self._reset_timer = self.set_timer(1.4, self._restore)

    def _restore(self) -> None:
        self.update("copy")
        self.remove_class("copied")
        self._reset_timer = None


class ShunyaCodeBlock(MarkdownFence):
    """Tonal code slab with a hairline header and copy action."""

    DEFAULT_CSS = """
    ShunyaCodeBlock {
        padding: 1 2;
        margin: 0 0 1 0;
        overflow: hidden hidden;
        width: 1fr;
        height: auto;
        background: $shunya-code-bg;
        border: none;
        border-left: solid $shunya-rule;
        color: $foreground;
    }

    ShunyaCodeBlock > .code-header {
        height: 1;
        width: 100%;
        padding: 0;
        margin: 0 0 1 0;
        background: transparent;
        border-bottom: none;
    }

    ShunyaCodeBlock > .code-header > .code-lang {
        width: 1fr;
        height: 1;
        color: $text-muted;
    }

    ShunyaCodeBlock > .code-header > .code-copy {
        width: auto;
        height: 1;
        color: $text-muted;
        transition: color 0.15s in_out_cubic;
    }

    ShunyaCodeBlock > .code-header > .code-copy:hover {
        color: $foreground;
    }

    ShunyaCodeBlock > .code-header > .code-copy.copied {
        color: $success;
    }

    ShunyaCodeBlock > .code-scroll {
        width: 100%;
        height: auto;
        overflow-x: auto;
        overflow-y: hidden;
        scrollbar-size-horizontal: 0;
        scrollbar-size-vertical: 0;
    }

    ShunyaCodeBlock > .code-scroll > #code-content {
        padding: 0;
        width: auto;
        min-width: 100%;
        color: $foreground;
    }
    """

    @property
    def allow_horizontal_scroll(self) -> bool:
        return False

    @classmethod
    def highlight(
        cls, code: str, language: str, ansi: bool = False, dark: bool = False
    ) -> Content:
        if ansi:
            if dark:
                from textual.highlight import ANSIDarkHighlightTheme as ThemeCls
            else:
                from textual.highlight import ANSILightHighlightTheme as ThemeCls
            return highlight(code, language=language or None, theme=ThemeCls)
        return highlight(code, language=language or None, theme=ShunyaHighlightTheme)

    def _header_label(self) -> str:
        label = self.lexer.strip().lower() if self.lexer else ""
        return label or "text"

    def _copy_context(self, block: MarkdownBlock) -> None:
        super()._copy_context(block)
        if isinstance(block, ShunyaCodeBlock):
            with suppress(NoMatches):
                self.query_one(".code-lang", Label).update(self._header_label())

    def compose(self) -> ComposeResult:
        with Horizontal(classes="code-header"):
            yield Label(self._header_label(), markup=False, classes="code-lang")
            yield _CodeCopyButton(lambda: self.code)
        with Horizontal(classes="code-scroll"):
            yield Label(self._highlighted_code, id="code-content", expand=True)


class ShunyaMarkdown(Markdown):
    """Markdown renderer using ShunyaCodeBlock for fenced and indented code."""

    BLOCKS = {
        **Markdown.BLOCKS,
        "fence": ShunyaCodeBlock,
        "code_block": ShunyaCodeBlock,
    }


