"""Auto-growing multiline prompt composer widget."""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from textual import events
from textual.message import Message
from textual.widgets import TextArea

MIN_PROMPT_LINES = 1
MAX_PROMPT_LINES = 8
_NEWLINE_KEYS = frozenset({"shift+enter", "ctrl+j", "alt+enter", "meta+enter"})
_FILTERED_KEYS = frozenset({"up", "down", "tab", "escape", "enter"})


class PromptInput(TextArea):
    """Minimal borderless TextArea that submits on Enter and grows with content."""

    class Submitted(Message):
        """Posted when the user submits the prompt with Enter."""

        def __init__(self, prompt: PromptInput, value: str) -> None:
            super().__init__()
            self.prompt = prompt
            self.value = value

    DEFAULT_CSS = """
    PromptInput {
        width: 1fr;
        height: 1;
        min-height: 1;
        max-height: 8;
        border: none;
        padding: 0;
        background: transparent;
        color: $foreground;
        scrollbar-size-vertical: 0;
        scrollbar-size-horizontal: 0;
    }

    PromptInput:focus {
        border: none;
        background: transparent;
    }

    PromptInput > .text-area--cursor {
        background: $foreground 80%;
        color: $background;
    }

    PromptInput > .text-area--selection {
        background: $shunya-user-bg;
    }

    PromptInput > .text-area--placeholder {
        color: $text-muted;
    }
    """

    def __init__(
        self,
        *,
        id: str | None = None,
        classes: str | None = None,
        key_filter: Callable[[events.Key], Awaitable[bool]] | None = None,
    ) -> None:
        super().__init__(
            "",
            soft_wrap=True,
            tab_behavior="focus",
            show_line_numbers=False,
            highlight_cursor_line=False,
            compact=True,
            id=id,
            classes=classes,
        )
        self._key_filter = key_filter

    @property
    def value(self) -> str:
        return self.text

    @value.setter
    def value(self, text: str) -> None:
        self.load_text(text)
        self.sync_height()

    @property
    def on_first_line(self) -> bool:
        return self.cursor_location[0] == 0

    @property
    def on_last_line(self) -> bool:
        return self.cursor_location[0] >= self.document.line_count - 1

    def cursor_to_end(self) -> None:
        self.move_cursor(self.document.end)

    def replace_range(
        self,
        start: tuple[int, int],
        end: tuple[int, int],
        text: str,
    ) -> None:
        self.replace(text, start, end, maintain_selection_offset=False)
        self.sync_height()

    def sync_height(self) -> None:
        try:
            wrapped_lines = self.wrapped_document.height
        except Exception:  # noqa: BLE001 - safe before mount/layout
            wrapped_lines = self.document.line_count
        lines = max(MIN_PROMPT_LINES, min(MAX_PROMPT_LINES, wrapped_lines))
        self.styles.height = lines

    def on_mount(self) -> None:
        self.sync_height()

    def on_resize(self, event: events.Resize) -> None:
        self.sync_height()

    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        self.sync_height()

    async def _on_key(self, event: events.Key) -> None:
        if self.read_only:
            return

        key = event.key
        # Preserve Ctrl+C for cancel/quit when nothing is selected in the prompt.
        if key == "ctrl+c" and not self.selected_text:
            event.stop()
            event.prevent_default()
            cancel = getattr(self.app, "action_cancel_or_quit", None)
            if callable(cancel):
                cancel()
            return

        if key in _NEWLINE_KEYS:
            event.stop()
            event.prevent_default()
            self._replace_via_keyboard("\n", *self.selection)
            return

        if key in _FILTERED_KEYS and self._key_filter is not None:
            if await self._key_filter(event):
                return

        if key == "enter":
            event.stop()
            event.prevent_default()
            self.post_message(self.Submitted(self, self.text))
            return

        await super()._on_key(event)
