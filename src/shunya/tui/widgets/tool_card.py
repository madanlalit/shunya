"""Collapsible bash tool call card widget (pi style)."""

from __future__ import annotations

from contextlib import suppress

from textual import events
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.css.query import NoMatches
from textual.widgets import Label, Static

from shunya.core.tools import ToolResult
from shunya.tui.format import fmt_elapsed_precise, single_line_command

MAX_HEADER_CMD_LEN = 88


class ToolCallCard(Vertical):
    """Quiet muted inline '$ <cmd>' block with expandable output."""

    DEFAULT_CSS = """
    ToolCallCard {
        width: 1fr;
        height: auto;
        margin: 0 0 1 0;
        padding: 0;
        background: $foreground 4%;
        border: none;
    }

    ToolCallCard.error {
        background: $error 8%;
    }

    ToolCallCard > .tool-header {
        width: 100%;
        height: 1;
        padding: 0 2;
        background: transparent;
    }

    ToolCallCard > .tool-header:hover {
        background: $foreground 4%;
    }

    ToolCallCard > .tool-header > .tool-command {
        width: 1fr;
        height: 1;
        color: $shunya-code-fg;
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

    ToolCallCard > .tool-header > .tool-meta {
        width: auto;
        height: 1;
        margin: 0 1 0 1;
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
        max-height: 16;
        padding: 0 2 1 2;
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
            yield Label("◌", classes="tool-glyph")
            yield Label("running", classes="tool-meta")
            yield Label("▸", classes="tool-chevron")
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
        dur = fmt_elapsed_precise(duration_s) if duration_s > 0 else ""
        if dur:
            meta_parts.append(dur)
        if not meta_parts:
            meta_parts.append("error" if result.is_error else "done")

        with suppress(NoMatches):
            self.query_one(".tool-glyph", Label).update("×" if result.is_error else "✓")
            self.query_one(".tool-meta", Label).update("  ·  ".join(meta_parts))
            self.query_one(".tool-output", Static).update(result.output)
