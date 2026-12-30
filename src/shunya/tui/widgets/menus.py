"""Slash command autocomplete menu and inline option picker widgets."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass

from textual import events
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.css.query import NoMatches
from textual.message import Message
from textual.widget import Widget
from textual.widgets import Label

from shunya.core.commands import CommandSpec
from shunya.core.mentions import MentionItem


@dataclass(frozen=True)
class PickerOption:
    """Single selectable entry shown inside OptionPicker."""

    id: str
    label: str
    meta: str = ""
    active: bool = False


class _SelectableMenu[T](Vertical):
    """Shared async-safe keyboard/mouse list mechanics for popup menus and pickers."""

    _row_class: str = ""
    _row_id_prefix: str = ""
    _require_items_for_open: bool = True
    _scroll_rows: bool = False

    def __init__(self, *, id: str | None = None, classes: str | None = None) -> None:
        super().__init__(id=id, classes=classes)
        self._items: list[T] = []
        self._index = 0
        self._render_lock = asyncio.Lock()
        self._render_gen = 0

    @property
    def is_open(self) -> bool:
        if self.has_class("hidden"):
            return False
        return bool(self._items) if self._require_items_for_open else True

    def selected(self) -> T | None:
        if not self._items:
            return None
        return self._items[self._index]

    async def _replace_items(
        self,
        container: Vertical | VerticalScroll,
        items: list[T],
        build_row: Callable[[int, T, int], Widget],
        *,
        initial_index: int = 0,
        hide_when_empty: bool = True,
        before_mount: Callable[[], None] | None = None,
    ) -> None:
        self._render_gen += 1
        gen = self._render_gen
        async with self._render_lock:
            if gen != self._render_gen:
                return
            self._items = list(items)
            self._index = initial_index
            if before_mount is not None:
                before_mount()
            await container.remove_children()
            if gen != self._render_gen:
                return
            if hide_when_empty and not self._items:
                self.add_class("hidden")
                return
            rows = [
                build_row(idx, item, self._index)
                for idx, item in enumerate(self._items)
            ]
            await container.mount(*rows)
            self.remove_class("hidden")
            if self._scroll_rows:
                self._scroll_selected_into_view()

    def move(self, delta: int) -> None:
        if not self._items:
            return
        self._index = (self._index + delta) % len(self._items)
        for idx, row in enumerate(self.query(f".{self._row_class}")):
            row.set_class(idx == self._index, "selected")
        if self._scroll_rows:
            self._scroll_selected_into_view()

    def _scroll_selected_into_view(self) -> None:
        with suppress(NoMatches):
            row = self.query_one(f"#{self._row_id_prefix}{self._index}", Horizontal)
            row.scroll_visible(animate=False)

    def hide(self) -> None:
        self._render_gen += 1
        self._items = []
        self._index = 0
        self.add_class("hidden")

    def _clicked_item(self, event: events.Click) -> T | None:
        for node in event.widget.ancestors_with_self:
            if node.id and node.id.startswith(self._row_id_prefix):
                with suppress(ValueError, IndexError):
                    idx = int(node.id.removeprefix(self._row_id_prefix))
                    return self._items[idx]
                return None
        return None


class SlashMenu(_SelectableMenu[CommandSpec]):
    """Compact autocomplete popup shown above the prompt for '/' commands."""

    _row_class = "slash-row"
    _row_id_prefix = "slash-opt-"

    class Picked(Message):
        """Posted when the user clicks a slash command row."""

        def __init__(self, spec: CommandSpec) -> None:
            super().__init__()
            self.spec = spec

    DEFAULT_CSS = """
    SlashMenu {
        width: 100%;
        height: auto;
        max-height: 10;
        margin: 1 0 0 0;
        padding: 0 1;
        background: $panel;
        border: solid $shunya-rule;
    }

    SlashMenu.hidden {
        display: none;
    }

    SlashMenu > .slash-row {
        width: 100%;
        height: 1;
        padding: 0 1;
    }

    SlashMenu > .slash-row.selected {
        background: $shunya-code-bg;
    }

    SlashMenu > .slash-row > .slash-name {
        width: 24;
        height: 1;
        color: $foreground;
    }

    SlashMenu > .slash-row > .slash-desc {
        width: 1fr;
        height: 1;
        color: $text-muted;
    }
    """

    async def set_items(self, items: list[CommandSpec]) -> None:
        def build_row(idx: int, spec: CommandSpec, selected_idx: int) -> Widget:
            label = f"/{spec.name}"
            if spec.usage:
                label += f" {spec.usage}"
            return Horizontal(
                Label(label, markup=False, classes="slash-name"),
                Label(spec.description, markup=False, classes="slash-desc"),
                id=f"{self._row_id_prefix}{idx}",
                classes="slash-row selected" if idx == selected_idx else "slash-row",
            )

        await self._replace_items(self, items, build_row)

    def on_click(self, event: events.Click) -> None:
        spec = self._clicked_item(event)
        if spec is not None:
            event.stop()
            self.post_message(self.Picked(spec))


class OptionPicker(_SelectableMenu[PickerOption]):
    """Inline selectable list docked above the prompt (for /settings and /resume)."""

    _row_class = "picker-row"
    _row_id_prefix = "picker-opt-"
    _require_items_for_open = False
    _scroll_rows = True

    class Selected(Message):
        """Posted when the user clicks an option row."""

        def __init__(self, option_id: str) -> None:
            super().__init__()
            self.option_id = option_id

    DEFAULT_CSS = """
    OptionPicker {
        width: 100%;
        height: auto;
        max-height: 14;
        margin: 1 0 0 0;
        padding: 1 2;
        background: $panel;
        border: solid $shunya-prompt-border;
    }

    OptionPicker.hidden {
        display: none;
    }

    OptionPicker > .picker-header {
        width: 100%;
        height: 1;
        margin: 0 0 1 0;
    }

    OptionPicker > .picker-header > .picker-title {
        width: 1fr;
        height: 1;
        color: $foreground;
        text-style: bold;
    }

    OptionPicker > .picker-header > .picker-hint {
        width: auto;
        height: 1;
        color: $text-muted;
    }

    OptionPicker > .picker-scroll {
        width: 100%;
        height: auto;
        max-height: 9;
        overflow-y: auto;
        scrollbar-size-vertical: 1;
    }

    OptionPicker > .picker-scroll > .picker-row {
        width: 100%;
        height: 1;
        padding: 0 1;
    }

    OptionPicker > .picker-scroll > .picker-row.selected {
        background: $shunya-code-bg;
    }

    OptionPicker > .picker-scroll > .picker-row > .picker-mark {
        width: 2;
        height: 1;
        color: $text-muted;
    }

    OptionPicker > .picker-scroll > .picker-row.active > .picker-mark {
        color: $primary;
    }

    OptionPicker > .picker-scroll > .picker-row > .picker-label {
        width: 1fr;
        height: 1;
        color: $foreground;
    }

    OptionPicker > .picker-scroll > .picker-row > .picker-meta {
        width: auto;
        height: 1;
        margin: 0 0 0 2;
        color: $text-muted;
    }
    """

    def compose(self) -> ComposeResult:
        with Horizontal(classes="picker-header"):
            yield Label("", markup=False, classes="picker-title")
            yield Label("", markup=False, classes="picker-hint")
        yield VerticalScroll(classes="picker-scroll")

    async def show_options(
        self,
        title: str,
        options: list[PickerOption],
        *,
        hint: str = "↑/↓ move · enter select · esc close",
    ) -> None:
        # Focus the currently active item when available.
        initial_index = next(
            (i for i, opt in enumerate(options) if opt.active),
            0,
        )

        def update_header() -> None:
            self.query_one(".picker-title", Label).update(title)
            self.query_one(".picker-hint", Label).update(hint)

        def build_row(idx: int, opt: PickerOption, selected_idx: int) -> Widget:
            cls = ["picker-row"]
            if idx == selected_idx:
                cls.append("selected")
            if opt.active:
                cls.append("active")
            return Horizontal(
                Label("●" if opt.active else " ", classes="picker-mark"),
                Label(opt.label, markup=False, classes="picker-label"),
                Label(opt.meta, markup=False, classes="picker-meta"),
                id=f"{self._row_id_prefix}{idx}",
                classes=" ".join(cls),
            )

        scroll = self.query_one(".picker-scroll", VerticalScroll)
        await self._replace_items(
            scroll,
            options,
            build_row,
            initial_index=initial_index,
            hide_when_empty=False,
            before_mount=update_header,
        )

    def on_click(self, event: events.Click) -> None:
        opt = self._clicked_item(event)
        if opt is not None:
            event.stop()
            self.post_message(self.Selected(opt.id))


class MentionMenu(_SelectableMenu[MentionItem]):
    """Compact fuzzy autocomplete popup for @file mentions."""

    _row_class = "mention-row"
    _row_id_prefix = "mention-opt-"
    _scroll_rows = True

    class Picked(Message):
        """Posted when the user clicks a mention suggestion row."""

        def __init__(self, item: MentionItem) -> None:
            super().__init__()
            self.item = item

    DEFAULT_CSS = """
    MentionMenu {
        width: 100%;
        height: auto;
        max-height: 12;
        margin: 1 0 0 0;
        padding: 0 1;
        background: $panel;
        border: solid $shunya-rule;
    }

    MentionMenu.hidden {
        display: none;
    }

    MentionMenu > .mention-scroll {
        width: 100%;
        height: auto;
        max-height: 10;
        overflow-y: auto;
        scrollbar-size-vertical: 1;
    }

    MentionMenu > .mention-scroll > .mention-row {
        width: 100%;
        height: 1;
        padding: 0 1;
    }

    MentionMenu > .mention-scroll > .mention-row.selected {
        background: $shunya-code-bg;
    }

    MentionMenu > .mention-scroll > .mention-row > .mention-label {
        width: 1fr;
        height: 1;
        color: $foreground;
    }
    """

    def compose(self) -> ComposeResult:
        yield VerticalScroll(classes="mention-scroll")

    async def set_items(self, items: list[MentionItem]) -> None:
        def build_row(idx: int, item: MentionItem, selected_idx: int) -> Widget:
            return Horizontal(
                Label(item.label, markup=False, classes="mention-label"),
                id=f"{self._row_id_prefix}{idx}",
                classes="mention-row selected" if idx == selected_idx else "mention-row",
            )

        scroll = self.query_one(".mention-scroll", VerticalScroll)
        await self._replace_items(scroll, items, build_row)

    def on_click(self, event: events.Click) -> None:
        item = self._clicked_item(event)
        if item is not None:
            event.stop()
            self.post_message(self.Picked(item))
