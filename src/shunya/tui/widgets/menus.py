"""Slash command autocomplete menu and inline option picker widgets."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from dataclasses import dataclass

from textual import events
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.css.query import NoMatches
from textual.message import Message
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


class SlashMenu(Vertical):
    """Compact autocomplete popup shown above the prompt for '/' commands."""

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

    def __init__(self, *, id: str | None = None, classes: str | None = None) -> None:
        super().__init__(id=id, classes=classes)
        self._items: list[CommandSpec] = []
        self._index = 0
        self._render_lock = asyncio.Lock()
        self._render_gen = 0

    @property
    def is_open(self) -> bool:
        return not self.has_class("hidden") and bool(self._items)

    def selected(self) -> CommandSpec | None:
        if not self._items:
            return None
        return self._items[self._index]

    async def set_items(self, items: list[CommandSpec]) -> None:
        self._render_gen += 1
        gen = self._render_gen
        async with self._render_lock:
            if gen != self._render_gen:
                return
            self._items = list(items)
            self._index = 0
            await self.remove_children()
            if gen != self._render_gen:
                return
            if not self._items:
                self.add_class("hidden")
                return
            rows = []
            for idx, spec in enumerate(self._items):
                label = f"/{spec.name}"
                if spec.usage:
                    label += f" {spec.usage}"
                row = Horizontal(
                    Label(label, markup=False, classes="slash-name"),
                    Label(spec.description, markup=False, classes="slash-desc"),
                    id=f"slash-opt-{idx}",
                    classes="slash-row selected" if idx == 0 else "slash-row",
                )
                rows.append(row)
            await self.mount(*rows)
            self.remove_class("hidden")

    def move(self, delta: int) -> None:
        if not self._items:
            return
        self._index = (self._index + delta) % len(self._items)
        for idx, row in enumerate(self.query(".slash-row")):
            row.set_class(idx == self._index, "selected")

    def hide(self) -> None:
        self._render_gen += 1
        self._items = []
        self._index = 0
        self.add_class("hidden")

    def on_click(self, event: events.Click) -> None:
        for node in event.widget.ancestors_with_self:
            if node.id and node.id.startswith("slash-opt-"):
                with suppress(ValueError, IndexError):
                    idx = int(node.id.removeprefix("slash-opt-"))
                    spec = self._items[idx]
                    event.stop()
                    self.post_message(self.Picked(spec))
                return


class OptionPicker(Vertical):
    """Inline selectable list docked above the prompt (for /settings and /resume)."""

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

    def __init__(self, *, id: str | None = None, classes: str | None = None) -> None:
        super().__init__(id=id, classes=classes)
        self._options: list[PickerOption] = []
        self._index = 0
        self._render_lock = asyncio.Lock()
        self._render_gen = 0

    @property
    def is_open(self) -> bool:
        return not self.has_class("hidden")

    def compose(self) -> ComposeResult:
        with Horizontal(classes="picker-header"):
            yield Label("", markup=False, classes="picker-title")
            yield Label("", markup=False, classes="picker-hint")
        yield VerticalScroll(classes="picker-scroll")

    def selected(self) -> PickerOption | None:
        if not self._options:
            return None
        return self._options[self._index]

    async def show_options(
        self,
        title: str,
        options: list[PickerOption],
        *,
        hint: str = "↑/↓ move · enter select · esc close",
    ) -> None:
        self._render_gen += 1
        gen = self._render_gen
        async with self._render_lock:
            if gen != self._render_gen:
                return
            self._options = list(options)
            # Focus the currently active item when available.
            self._index = next(
                (i for i, opt in enumerate(self._options) if opt.active),
                0,
            )
            self.query_one(".picker-title", Label).update(title)
            self.query_one(".picker-hint", Label).update(hint)
            scroll = self.query_one(".picker-scroll", VerticalScroll)
            await scroll.remove_children()
            if gen != self._render_gen:
                return
            rows = []
            for idx, opt in enumerate(self._options):
                cls = ["picker-row"]
                if idx == self._index:
                    cls.append("selected")
                if opt.active:
                    cls.append("active")
                rows.append(
                    Horizontal(
                        Label("●" if opt.active else " ", classes="picker-mark"),
                        Label(opt.label, markup=False, classes="picker-label"),
                        Label(opt.meta, markup=False, classes="picker-meta"),
                        id=f"picker-opt-{idx}",
                        classes=" ".join(cls),
                    )
                )
            await scroll.mount(*rows)
            self.remove_class("hidden")
            self._scroll_selected_into_view()

    def move(self, delta: int) -> None:
        if not self._options:
            return
        self._index = (self._index + delta) % len(self._options)
        for idx, row in enumerate(self.query(".picker-row")):
            row.set_class(idx == self._index, "selected")
        self._scroll_selected_into_view()

    def _scroll_selected_into_view(self) -> None:
        with suppress(NoMatches):
            row = self.query_one(f"#picker-opt-{self._index}", Horizontal)
            row.scroll_visible(animate=False)

    def hide(self) -> None:
        self._render_gen += 1
        self._options = []
        self._index = 0
        self.add_class("hidden")

    def on_click(self, event: events.Click) -> None:
        for node in event.widget.ancestors_with_self:
            if node.id and node.id.startswith("picker-opt-"):
                with suppress(ValueError, IndexError):
                    idx = int(node.id.removeprefix("picker-opt-"))
                    opt = self._options[idx]
                    event.stop()
                    self.post_message(self.Selected(opt.id))
                return


class MentionMenu(Vertical):
    """Compact fuzzy autocomplete popup for @file mentions."""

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

    def __init__(self, *, id: str | None = None, classes: str | None = None) -> None:
        super().__init__(id=id, classes=classes)
        self._items: list[MentionItem] = []
        self._index = 0
        self._render_lock = asyncio.Lock()
        self._render_gen = 0

    @property
    def is_open(self) -> bool:
        return not self.has_class("hidden") and bool(self._items)

    def compose(self) -> ComposeResult:
        yield VerticalScroll(classes="mention-scroll")

    def selected(self) -> MentionItem | None:
        if not self._items:
            return None
        return self._items[self._index]

    async def set_items(self, items: list[MentionItem]) -> None:
        self._render_gen += 1
        gen = self._render_gen
        async with self._render_lock:
            if gen != self._render_gen:
                return
            self._items = list(items)
            self._index = 0
            scroll = self.query_one(".mention-scroll", VerticalScroll)
            await scroll.remove_children()
            if gen != self._render_gen:
                return
            if not self._items:
                self.add_class("hidden")
                return
            rows = [
                Horizontal(
                    Label(item.label, markup=False, classes="mention-label"),
                    id=f"mention-opt-{idx}",
                    classes="mention-row selected" if idx == 0 else "mention-row",
                )
                for idx, item in enumerate(self._items)
            ]
            await scroll.mount(*rows)
            self.remove_class("hidden")
            self._scroll_selected_into_view()

    def move(self, delta: int) -> None:
        if not self._items:
            return
        self._index = (self._index + delta) % len(self._items)
        for idx, row in enumerate(self.query(".mention-row")):
            row.set_class(idx == self._index, "selected")
        self._scroll_selected_into_view()

    def _scroll_selected_into_view(self) -> None:
        with suppress(NoMatches):
            row = self.query_one(f"#mention-opt-{self._index}", Horizontal)
            row.scroll_visible(animate=False)

    def hide(self) -> None:
        self._render_gen += 1
        self._items = []
        self._index = 0
        self.add_class("hidden")

    def on_click(self, event: events.Click) -> None:
        for node in event.widget.ancestors_with_self:
            if node.id and node.id.startswith("mention-opt-"):
                with suppress(ValueError, IndexError):
                    idx = int(node.id.removeprefix("mention-opt-"))
                    item = self._items[idx]
                    event.stop()
                    self.post_message(self.Picked(item))
                return


