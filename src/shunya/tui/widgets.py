"""Custom Textual widgets for bash tool calls and command approval."""

from __future__ import annotations

from contextlib import suppress

from textual import events
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.css.query import NoMatches
from textual.message import Message
from textual.widgets import Label, Static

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
