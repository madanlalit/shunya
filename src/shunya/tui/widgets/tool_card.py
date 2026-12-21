"""Collapsible bash tool call card widget (pi style)."""

from __future__ import annotations

from contextlib import suppress

from textual import events
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.css.query import NoMatches
from textual.widgets import Label, Static

from shunya.core.tools import ToolResult
from shunya.tui.format import single_line_command

MAX_HEADER_CMD_LEN = 88


class ToolCallCard(Vertical):
    """Quiet muted inline '$ <cmd>' block with expandable output."""

    DEFAULT_CSS = """
    ToolCallCard {
        width: 1fr;
        height: auto;
        margin: 1 0 0 0;
        padding: 1 2;
        background: $shunya-code-bg;
        border: none;
    }

    ToolCallCard.error {
        background: $shunya-error-bg;
    }

    ToolCallCard > .tool-header {
        width: 100%;
        height: 1;
        padding: 0;
        background: transparent;
    }

    ToolCallCard:hover {
        background: $shunya-inline-code-bg;
    }

    ToolCallCard.error:hover {
        background: $shunya-error-hover-bg;
    }

    ToolCallCard > .tool-header > .tool-command {
        width: 1fr;
        height: 1;
        color: $shunya-code-fg;
    }

    ToolCallCard > .tool-header > .tool-meta {
        display: none;
        width: auto;
        height: 1;
        margin: 0 0 0 2;
        color: $text-muted;
    }

    ToolCallCard.error > .tool-header > .tool-meta {
        display: block;
        color: $error;
    }

    ToolCallCard > .tool-body {
        display: none;
        width: 100%;
        height: auto;
        max-height: 16;
        padding: 1 0 0 0;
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
        color: $text-muted;
    }
    """

    def __init__(self, command: str) -> None:
        super().__init__()
        self.command = command
        self._result: ToolResult | None = None

    def compose(self) -> ComposeResult:
        with Horizontal(classes="tool-header"):
            yield Label(
                f"$ {single_line_command(self.command, MAX_HEADER_CMD_LEN)}",
                classes="tool-command",
            )
            yield Label("", classes="tool-meta")
        with VerticalScroll(classes="tool-body"):
            if "\n" in self.command.strip() or len(self.command.strip()) > MAX_HEADER_CMD_LEN:
                yield Static(f"$ {self.command}", markup=False, classes="tool-full-cmd")
            yield Static("", markup=False, classes="tool-output")

    def on_click(self, event: events.Click) -> None:
        if any(
            node.has_class("tool-header") for node in event.widget.ancestors_with_self
        ):
            event.stop()
            self.toggle_expanded()

    def toggle_expanded(self) -> None:
        self.toggle_class("expanded")

    def finish(self, result: ToolResult, duration_s: float) -> None:
        self._result = result
        self.remove_class("ok", "error")
        self.add_class("error" if result.is_error else "ok")

        with suppress(NoMatches):
            if result.is_error:
                label = (
                    f"exit {result.exit_code}"
                    if result.exit_code is not None and result.exit_code != 0
                    else "error"
                )
                self.query_one(".tool-meta", Label).update(label)
            else:
                self.query_one(".tool-meta", Label).update("")
            self.query_one(".tool-output", Static).update(result.output)
