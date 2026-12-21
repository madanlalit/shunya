"""Custom Textual widgets for bash tool calls and command approval."""

from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass

from textual import events
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.content import Content
from textual.css.query import NoMatches
from textual.message import Message
from textual.widgets import Label, Static

from shunya.core.agent import AgentSession
from shunya.core.commands import CommandSpec
from shunya.core.permissions import ApprovalDecision, ApprovalRequest
from shunya.core.tools import ToolResult

MAX_HEADER_CMD_LEN = 88


def _single_line_command(command: str, max_len: int = MAX_HEADER_CMD_LEN) -> str:
    compact = " ".join(command.strip().splitlines())
    if len(compact) <= max_len:
        return compact
    return compact[: max_len - 1] + "…"


def _fmt_duration(seconds: float) -> str:
    if seconds <= 0:
        return ""
    if seconds < 0.1:
        return "<0.1s"
    if seconds < 60:
        return f"{seconds:.1f}s"
    total = int(seconds)
    return f"{total // 60}m {total % 60}s"


class ToolCallCard(Vertical):
    """Collapsible monochrome card displaying a bash tool call and its output."""

    DEFAULT_CSS = """
    ToolCallCard {
        width: 1fr;
        height: auto;
        margin: 1 0;
        background: $shunya-code-bg;
        border: solid $shunya-rule;
    }

    ToolCallCard > .tool-header {
        width: 100%;
        height: 1;
        padding: 0 1;
        background: transparent;
    }

    ToolCallCard > .tool-header:hover {
        background: $foreground 4%;
    }

    ToolCallCard > .tool-header > .tool-glyph {
        width: 2;
        height: 1;
        color: $text-muted;
    }

    ToolCallCard.ok > .tool-header > .tool-glyph {
        color: $success;
    }

    ToolCallCard.error > .tool-header > .tool-glyph {
        color: $error;
    }

    ToolCallCard > .tool-header > .tool-command {
        width: 1fr;
        height: 1;
        color: $shunya-code-fg;
    }

    ToolCallCard > .tool-header > .tool-meta {
        width: auto;
        height: 1;
        margin: 0 1 0 2;
        color: $text-muted;
    }

    ToolCallCard > .tool-header > .tool-chevron {
        width: 1;
        height: 1;
        color: $text-muted;
    }

    ToolCallCard > .tool-body {
        display: none;
        width: 100%;
        height: auto;
        max-height: 18;
        padding: 1 2;
        border-top: solid $shunya-rule;
        overflow-y: auto;
        scrollbar-size-vertical: 1;
    }

    ToolCallCard.expanded > .tool-body {
        display: block;
    }

    ToolCallCard > .tool-body > .tool-full-cmd {
        width: 1fr;
        height: auto;
        color: $text-secondary;
        margin: 0 0 1 0;
    }

    ToolCallCard > .tool-body > .tool-output {
        width: 1fr;
        height: auto;
        color: $foreground 88%;
    }
    """

    def __init__(self, command: str) -> None:
        super().__init__()
        self.command = command
        self._result: ToolResult | None = None

    def compose(self) -> ComposeResult:
        with Horizontal(classes="tool-header"):
            yield Label("◌", classes="tool-glyph")
            yield Label(f"$ {_single_line_command(self.command)}", classes="tool-command")
            yield Label("running", classes="tool-meta")
            yield Label("▸", classes="tool-chevron")
        with VerticalScroll(classes="tool-body"):
            if "\n" in self.command.strip() or len(self.command.strip()) > MAX_HEADER_CMD_LEN:
                yield Static(f"$ {self.command}", markup=False, classes="tool-full-cmd")
            yield Static("", markup=False, classes="tool-output")

    def on_click(self, event: events.Click) -> None:
        # Toggle expand/collapse when clicking anywhere on the header row.
        if any(node.has_class("tool-header") for node in event.widget.ancestors_with_self):
            event.stop()
            self.toggle_expanded()

    def toggle_expanded(self) -> None:
        expanded = self.toggle_class("expanded")
        with suppress(NoMatches):
            self.query_one(".tool-chevron", Label).update("▾" if expanded else "▸")

    def finish(self, result: ToolResult, duration_s: float) -> None:
        self._result = result
        self.remove_class("ok", "error")
        self.add_class("error" if result.is_error else "ok")

        meta_parts: list[str] = []
        if result.exit_code is not None and result.exit_code != 0:
            meta_parts.append(f"exit {result.exit_code}")
        dur = _fmt_duration(duration_s)
        if dur:
            meta_parts.append(dur)
        if not meta_parts:
            meta_parts.append("error" if result.is_error else "done")

        with suppress(NoMatches):
            self.query_one(".tool-glyph", Label).update("×" if result.is_error else "✓")
            self.query_one(".tool-meta", Label).update("  ·  ".join(meta_parts))
            self.query_one(".tool-output", Static).update(result.output)


class ApprovalBar(Vertical):
    """Inline confirmation bar shown above the input panel for bash commands."""

    class Resolved(Message):
        """Posted when the user clicks one of the approval choices."""

        def __init__(self, decision: ApprovalDecision) -> None:
            super().__init__()
            self.decision = decision

    DEFAULT_CSS = """
    ApprovalBar {
        width: 100%;
        height: auto;
        margin: 1 0 0 0;
        padding: 1 2;
        background: $panel;
        border: solid $warning;
    }

    ApprovalBar.hidden {
        display: none;
    }

    ApprovalBar > .approval-header {
        width: 100%;
        height: 1;
        margin: 0 0 1 0;
    }

    ApprovalBar > .approval-header > .approval-title {
        width: auto;
        height: 1;
        color: $warning;
        text-style: bold;
    }

    ApprovalBar > .approval-header > .approval-cwd {
        width: 1fr;
        height: 1;
        margin: 0 0 0 2;
        color: $text-muted;
    }

    ApprovalBar > .approval-cmd-scroll {
        width: 100%;
        height: auto;
        max-height: 8;
        padding: 0 1;
        margin: 0 0 1 0;
        background: $shunya-code-bg;
        border-left: solid $shunya-rule;
        overflow-y: auto;
    }

    ApprovalBar > .approval-cmd-scroll > .approval-cmd {
        width: 1fr;
        height: auto;
        color: $shunya-code-fg;
    }

    ApprovalBar > .approval-actions {
        width: 100%;
        height: 1;
    }

    ApprovalBar > .approval-actions > .approval-btn {
        width: auto;
        height: 1;
        margin: 0 3 0 0;
        color: $text-muted;
    }

    ApprovalBar > .approval-actions > .approval-btn:hover {
        color: $foreground;
    }

    ApprovalBar > .approval-actions > .approval-btn.primary {
        color: $foreground;
    }
    """

    def compose(self) -> ComposeResult:
        with Horizontal(classes="approval-header"):
            yield Label("run bash?", classes="approval-title")
            yield Label("", classes="approval-cwd")
        with VerticalScroll(classes="approval-cmd-scroll"):
            yield Static("", markup=False, classes="approval-cmd")
        with Horizontal(classes="approval-actions"):
            yield Static("[y] allow once", id="approve-once", classes="approval-btn primary")
            yield Static("[a] allow session", id="approve-session", classes="approval-btn")
            yield Static("[n / esc] deny", id="approve-deny", classes="approval-btn")

    def show_request(self, req: ApprovalRequest) -> None:
        self.query_one(".approval-cwd", Label).update(str(req.cwd))
        self.query_one(".approval-cmd", Static).update(f"$ {req.command}")
        self.query_one(".approval-cmd-scroll", VerticalScroll).scroll_home(
            animate=False
        )
        self.remove_class("hidden")

    def hide(self) -> None:
        self.add_class("hidden")

    def on_click(self, event: events.Click) -> None:
        widget_id = event.widget.id
        if widget_id == "approve-once":
            event.stop()
            self.post_message(self.Resolved("allow_once"))
        elif widget_id == "approve-session":
            event.stop()
            self.post_message(self.Resolved("allow_session"))
        elif widget_id == "approve-deny":
            event.stop()
            self.post_message(self.Resolved("deny"))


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

    @property
    def is_open(self) -> bool:
        return not self.has_class("hidden") and bool(self._items)

    def selected(self) -> CommandSpec | None:
        if not self._items:
            return None
        return self._items[self._index]

    async def set_items(self, items: list[CommandSpec]) -> None:
        self._items = list(items)
        self._index = 0
        await self.remove_children()
        if not self._items:
            self.add_class("hidden")
            return
        rows = []
        for idx, spec in enumerate(self._items):
            label = f"/{spec.name}"
            if spec.usage:
                label += f" {spec.usage}"
            row = Horizontal(
                Label(label, classes="slash-name"),
                Label(spec.description, classes="slash-desc"),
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

    @property
    def is_open(self) -> bool:
        return not self.has_class("hidden")

    def compose(self) -> ComposeResult:
        with Horizontal(classes="picker-header"):
            yield Label("", classes="picker-title")
            yield Label("", classes="picker-hint")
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
                    Label(opt.label, classes="picker-label"),
                    Label(opt.meta, classes="picker-meta"),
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


def _fmt_tok(n: int) -> str:
    if n >= 999_500:
        return f"{n / 1_000_000:.1f}".rstrip("0").rstrip(".") + "m"
    if n >= 1_000:
        return f"{n / 1_000:.1f}".rstrip("0").rstrip(".") + "k"
    return str(n)


def _ctx_bar(used: int, window: int, width: int = 18) -> Content:
    ratio = min(1.0, used / window) if window > 0 else 0.0
    filled = int(round(ratio * width))
    if used > 0 and filled == 0:
        filled = 1
    empty = max(0, width - filled)
    if ratio >= 0.9:
        accent = "$error"
    elif ratio >= 0.7:
        accent = "$warning"
    else:
        accent = "$primary"
    parts: list[tuple[str, str]] = []
    if filled:
        parts.append(("━" * filled, accent))
    if empty:
        parts.append(("─" * empty, "$shunya-rule"))
    return Content.assemble(*parts)


class UsagePanel(Vertical):
    """Polished dismissible usage card docked above the input panel."""

    class Closed(Message):
        """Posted when the user clicks to dismiss the usage panel."""

    DEFAULT_CSS = """
    UsagePanel {
        width: 100%;
        height: auto;
        margin: 1 0 0 0;
        padding: 1 2;
        background: $panel;
        border: solid $shunya-prompt-border;
    }

    UsagePanel.hidden {
        display: none;
    }

    UsagePanel > .usage-header {
        width: 100%;
        height: 1;
        margin: 0 0 1 0;
    }

    UsagePanel > .usage-header > .usage-title {
        width: 1fr;
        height: 1;
        color: $foreground;
        text-style: bold;
    }

    UsagePanel > .usage-header > .usage-hint {
        width: auto;
        height: 1;
        color: $text-muted;
    }

    UsagePanel > .usage-row {
        width: 100%;
        height: 1;
    }

    UsagePanel > .usage-row > .usage-label {
        width: 12;
        height: 1;
        color: $text-muted;
    }

    UsagePanel > .usage-row > .usage-value {
        width: auto;
        height: 1;
        color: $foreground;
    }

    UsagePanel > .usage-row > .usage-meta {
        width: 1fr;
        height: 1;
        margin: 0 0 0 2;
        color: $text-muted;
    }

    UsagePanel > .usage-row.hidden {
        display: none;
    }
    """

    @property
    def is_open(self) -> bool:
        return not self.has_class("hidden")

    def compose(self) -> ComposeResult:
        with Horizontal(classes="usage-header"):
            yield Label("usage", classes="usage-title")
            yield Label("esc close", classes="usage-hint")
        with Horizontal(classes="usage-row"):
            yield Label("model", classes="usage-label")
            yield Static("", id="usage-model", classes="usage-value")
            yield Static("", id="usage-model-meta", classes="usage-meta")
        with Horizontal(id="usage-session-row", classes="usage-row hidden"):
            yield Label("session", classes="usage-label")
            yield Static("", id="usage-session", classes="usage-value")
        with Horizontal(classes="usage-row"):
            yield Label("context", classes="usage-label")
            yield Static("", id="usage-bar", classes="usage-value")
            yield Static("", id="usage-ctx-meta", classes="usage-meta")
        with Horizontal(classes="usage-row"):
            yield Label("last turn", classes="usage-label")
            yield Static("", id="usage-last", classes="usage-value")
            yield Static("", id="usage-last-meta", classes="usage-meta")
        with Horizontal(classes="usage-row"):
            yield Label("total", classes="usage-label")
            yield Static("", id="usage-total", classes="usage-value")
            yield Static("", id="usage-total-meta", classes="usage-meta")

    def show_usage(self, session: AgentSession, context_window: int) -> None:
        self.query_one("#usage-model", Static).update(session.model)
        self.query_one("#usage-model-meta", Static).update(
            f"permissions: {session.permissions.mode}"
        )

        sid = session.store.session_id if session.store is not None else None
        sid_row = self.query_one("#usage-session-row", Horizontal)
        if sid:
            self.query_one("#usage-session", Static).update(sid)
            sid_row.remove_class("hidden")
        else:
            sid_row.add_class("hidden")

        ctx_used = session.last_usage.prompt_tokens + session.last_usage.completion_tokens
        ratio = min(1.0, ctx_used / context_window) if context_window > 0 else 0.0
        pct = int(round(ratio * 100))
        if ratio >= 0.9:
            pct_style = "$error"
        elif ratio >= 0.7:
            pct_style = "$warning"
        else:
            pct_style = "$primary"

        self.query_one("#usage-bar", Static).update(_ctx_bar(ctx_used, context_window))
        self.query_one("#usage-ctx-meta", Static).update(
            Content.assemble(
                (_fmt_tok(ctx_used), "$foreground"),
                (f" / {_fmt_tok(context_window)}", "$text-muted"),
                (f"  {pct}%", pct_style),
            )
        )

        last = session.last_turn_usage
        self.query_one("#usage-last", Static).update(f"{_fmt_tok(last.total_tokens)} tok")
        self.query_one("#usage-last-meta", Static).update(
            f"in {_fmt_tok(last.prompt_tokens)}  out {_fmt_tok(last.completion_tokens)}"
        )

        total = session.usage
        self.query_one("#usage-total", Static).update(f"{_fmt_tok(total.total_tokens)} tok")
        self.query_one("#usage-total-meta", Static).update(
            f"in {_fmt_tok(total.prompt_tokens)}  out {_fmt_tok(total.completion_tokens)}"
        )

        self.remove_class("hidden")

    def hide(self) -> None:
        self.add_class("hidden")

    def on_click(self, event: events.Click) -> None:
        event.stop()
        self.post_message(self.Closed())
