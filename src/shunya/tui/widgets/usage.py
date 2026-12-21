"""Dismissible usage summary panel widget."""

from __future__ import annotations

from textual import events
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.content import Content
from textual.message import Message
from textual.widgets import Label, Static

from shunya.core.agent import AgentSession
from shunya.tui.format import context_accent, context_bar, context_ratio, fmt_tokens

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
        ratio = context_ratio(ctx_used, context_window)
        pct = int(round(ratio * 100))
        pct_style = context_accent(ratio)

        self.query_one("#usage-bar", Static).update(context_bar(ctx_used, context_window))
        self.query_one("#usage-ctx-meta", Static).update(
            Content.assemble(
                (fmt_tokens(ctx_used), "$foreground"),
                (f" / {fmt_tokens(context_window)}", "$text-muted"),
                (f"  {pct}%", pct_style),
            )
        )

        last = session.last_turn_usage
        self.query_one("#usage-last", Static).update(f"{fmt_tokens(last.total_tokens)} tok")
        self.query_one("#usage-last-meta", Static).update(
            f"in {fmt_tokens(last.prompt_tokens)}  out {fmt_tokens(last.completion_tokens)}"
        )

        total = session.usage
        self.query_one("#usage-total", Static).update(f"{fmt_tokens(total.total_tokens)} tok")
        self.query_one("#usage-total-meta", Static).update(
            f"in {fmt_tokens(total.prompt_tokens)}  out {fmt_tokens(total.completion_tokens)}"
        )

        self.remove_class("hidden")

    def hide(self) -> None:
        self.add_class("hidden")

    def on_click(self, event: events.Click) -> None:
        event.stop()
        self.post_message(self.Closed())
