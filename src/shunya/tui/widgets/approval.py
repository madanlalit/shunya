"""Inline command approval bar widget."""

from __future__ import annotations

from textual import events
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.message import Message
from textual.widgets import Label, Static

from shunya.core.permissions import ApprovalDecision, ApprovalRequest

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
            yield Label("", markup=False, classes="approval-cwd")
        with VerticalScroll(classes="approval-cmd-scroll"):
            yield Static("", markup=False, classes="approval-cmd")
        with Horizontal(classes="approval-actions"):
            yield Static("[y] allow once", markup=False, id="approve-once", classes="approval-btn primary")
            yield Static("[a] allow session", markup=False, id="approve-session", classes="approval-btn")
            yield Static("[n / esc] deny", markup=False, id="approve-deny", classes="approval-btn")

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


