"""Textual TUI for shunya."""

from __future__ import annotations

import asyncio
import json
import os
import time
import tomllib
from collections import deque
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pygments.token import Token
from textual import events, work
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.content import Content
from textual.css.query import NoMatches
from textual.highlight import HighlightTheme, highlight
from textual.theme import Theme
from textual.timer import Timer
from textual.widgets import Input, Label, Markdown, Static
from textual.widgets._markdown import MarkdownBlock, MarkdownFence
from textual.worker import Worker

if TYPE_CHECKING:
    from markdown_it.token import Token as MarkdownToken

from shunya.config import (
    DEFAULT_CONTEXT_WINDOW,
    DEFAULT_MODEL,
    DEFAULT_THEME as DEFAULT_THEME_NAME,
    SHUNYA_HOME,
    THEMES_DIR,
)
from shunya.core.agent import (
    AgentEvent,
    AgentSession,
    MaxTurnsReached,
    ToolCallFinished,
    ToolCallStarted,
)
from shunya.core.commands import (
    CommandSpec,
    match_commands,
    parse_permission_mode,
    parse_slash_command,
)
from shunya.core.permissions import ApprovalDecision, ApprovalRequest
from shunya.core.sessions import SessionError, SessionStore, ToolReplayMeta
from shunya.core.tools import ToolResult
from shunya.tui.widgets import (
    ApprovalBar,
    OptionPicker,
    PickerOption,
    SlashMenu,
    ToolCallCard,
    UsagePanel,
)

FLUSH_INTERVAL = 0.05
SPINNER_FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

# Graphite monochrome: layered neutrals with a single bright ink.
FG = "#ededf0"
FG_SECONDARY = "#b9b9c0"
MUTED = "#6f6f78"
ACCENT = "#d6d6dd"
STEEL = "#9a9aa3"
SAGE = "#b0b0b8"
ERROR_INK = "#f5f5f8"
PROMPT_BORDER = "#5c5c66"
PROMPT_BORDER_ACTIVE = "ansi_default"
CODE_FG = "#e6e6eb"
RULE = "#3f3f47"
QUOTE_RULE = "#4a4a52"
USER_BG = "#141417"
ASSISTANT_BG = "#18181b"
CODE_BG = "#202024"
INLINE_CODE_BG = "#2a2a2f"

# Custom CSS variables and their defaults. Themes can override these
# via a `[theme.variables]` table.
THEME_VARIABLE_DEFAULTS = {
    "shunya-prompt-border": PROMPT_BORDER,
    "shunya-prompt-border-active": PROMPT_BORDER_ACTIVE,
    "shunya-code-fg": CODE_FG,
    "shunya-rule": RULE,
    "shunya-quote-rule": QUOTE_RULE,
    "shunya-user-bg": USER_BG,
    "shunya-assistant-bg": ASSISTANT_BG,
    "shunya-code-bg": CODE_BG,
    "shunya-inline-code-bg": INLINE_CODE_BG,
}

DEFAULT_THEME = Theme(
    name="shunya-dark",
    primary=ACCENT,
    secondary=STEEL,
    accent=ACCENT,
    foreground=FG,
    background="ansi_default",
    surface="ansi_default",
    panel="ansi_default",
    boost="ansi_default",
    error=ERROR_INK,
    success=SAGE,
    warning=ACCENT,
    dark=True,
    ansi=True,
    variables={
        "ansi-background": "ansi_default",
        "ansi-foreground": "ansi_default",
        "text-muted": MUTED,
        "text-secondary": FG_SECONDARY,
        "scrollbar": "#2c2c31",
        "scrollbar-hover": "#46464d",
        "scrollbar-active": "#5f5f68",
        "scrollbar-background": "ansi_default",
        "markdown-h1-color": FG,
        "markdown-h1-text-style": "bold",
        "markdown-h2-color": FG,
        "markdown-h2-text-style": "bold",
        "markdown-h3-color": FG_SECONDARY,
        "markdown-h3-text-style": "bold",
        "markdown-h4-color": FG_SECONDARY,
        "markdown-h4-text-style": "bold",
        "markdown-h5-color": MUTED,
        "markdown-h5-text-style": "bold",
        "markdown-h6-color": MUTED,
        "markdown-h6-text-style": "",
        **THEME_VARIABLE_DEFAULTS,
    },
)

THEME_KEYS = {
    "primary",
    "secondary",
    "warning",
    "error",
    "success",
    "accent",
    "foreground",
    "background",
    "surface",
    "panel",
    "boost",
    "dark",
}


class ShunyaHighlightTheme(HighlightTheme):
    """Quiet, desaturated syntax highlighting derived from the active theme."""

    STYLES = {
        Token.Comment: "$text-muted italic",
        Token.Error: "$text-error on $error-muted",
        Token.Generic.Strong: "bold",
        Token.Generic.Emph: "italic",
        Token.Generic.Error: "$text-error on $error-muted",
        Token.Generic.Heading: "$text bold",
        Token.Generic.Subheading: "$text",
        Token.Keyword: "$text-primary bold",
        Token.Keyword.Constant: "$text-primary bold",
        Token.Keyword.Namespace: "$text-primary bold",
        Token.Keyword.Type: "$text-secondary",
        Token.Literal.Number: "$text-warning",
        Token.Literal.String: "$text-success",
        Token.Literal.String.Backtick: "$text-muted",
        Token.Literal.String.Doc: "$text-muted italic",
        Token.Literal.String.Double: "$text-success",
        Token.Literal.String.Interpol: "$text-primary",
        Token.Name: "$text",
        Token.Name.Attribute: "$text-secondary",
        Token.Name.Builtin: "$text-secondary",
        Token.Name.Builtin.Pseudo: "$text-muted italic",
        Token.Name.Class: "$text bold",
        Token.Name.Constant: "$text-warning",
        Token.Name.Decorator: "$text-primary",
        Token.Name.Function: "$text-secondary",
        Token.Name.Function.Magic: "$text-secondary",
        Token.Name.Tag: "$text-primary",
        Token.Name.Variable: "$text",
        Token.Operator: "$text-muted",
        Token.Operator.Word: "$text-primary",
        Token.Punctuation: "$text-muted",
        Token.Whitespace: "",
    }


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
        padding: 0;
        margin: 1 0;
        overflow: hidden hidden;
        width: 1fr;
        height: auto;
        background: $shunya-code-bg;
        border: solid $shunya-rule;
        color: $foreground;
    }

    ShunyaCodeBlock > .code-header {
        height: 2;
        width: 100%;
        padding: 0 2;
        background: transparent;
        border-bottom: solid $shunya-rule;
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
        padding: 1 2;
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
            yield Label(self._header_label(), classes="code-lang")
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


def _theme_from_file(path: Path) -> Theme | None:
    """Load a Theme from a TOML file, or return None if it can't be parsed."""
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return None

    section = data.get("theme", data)
    if not isinstance(section, dict):
        return None

    name = section.get("name") or path.stem
    kwargs = {key: section[key] for key in THEME_KEYS if key in section}
    variables = section.get("variables", {})
    if not isinstance(variables, dict):
        variables = {}
    try:
        theme = Theme(name=str(name), variables=variables, **kwargs)
        theme.to_color_system()
    except Exception:  # noqa: BLE001 - ignore malformed user themes
        return None
    return theme


def _discover_themes() -> dict[str, Theme]:
    """Load custom themes from ~/.shunya/themes/*.toml and ~/.shunya/theme.toml."""
    themes: dict[str, Theme] = {}
    if THEMES_DIR.is_dir():
        for path in sorted(THEMES_DIR.glob("*.toml")):
            theme = _theme_from_file(path)
            if theme is not None:
                themes[theme.name] = theme

    single = SHUNYA_HOME / "theme.toml"
    if single.is_file():
        theme = _theme_from_file(single)
        if theme is not None:
            themes[theme.name] = theme
    return themes


def _now_str() -> str:
    return datetime.now().strftime("%H:%M")


def _short_cwd(path: Path | None = None) -> str:
    cwd = str(path.resolve()) if path is not None else os.getcwd()
    home = os.path.expanduser("~")
    if cwd == home:
        return "~"
    if cwd.startswith(home + os.sep):
        return "~" + cwd[len(home) :]
    return cwd


def _shimmer(text: str, phase: int, highlight_style: str, base_style: str) -> Content:
    """Return text with a quiet moving highlight for the thinking state."""
    window = 3
    span = len(text) + window
    pos = phase % span - window
    parts: list[tuple[str, str]] = []
    for i, ch in enumerate(text):
        style = highlight_style if pos <= i < pos + window else base_style
        parts.append((ch, style))
    return Content.assemble(*parts)


def _fmt_elapsed(seconds: float) -> str:
    total = int(seconds)
    if total < 60:
        return f"{total}s"
    return f"{total // 60}m {total % 60}s"


def _fmt_elapsed_precise(seconds: float) -> str:
    if seconds < 0.1:
        return "<0.1s"
    if seconds < 60:
        return f"{seconds:.1f}s"
    total = int(seconds)
    return f"{total // 60}m {total % 60}s"


def _fmt_tokens(n: int) -> str:
    if n >= 999_500:
        return f"{n / 1_000_000:.1f}".rstrip("0").rstrip(".") + "m"
    if n >= 1_000:
        return f"{n / 1_000:.1f}".rstrip("0").rstrip(".") + "k"
    return str(n)


def _context_ratio(used: int, window: int) -> float:
    return min(1.0, used / window) if window > 0 else 0.0


def _context_accent(ratio: float) -> str:
    if ratio >= 0.9:
        return "$error"
    if ratio >= 0.7:
        return "$warning"
    return "$primary"


def _context_readout(used: int, window: int) -> Content:
    """Minimal tabular context usage readout."""
    ratio = _context_ratio(used, window)
    pct = int(round(ratio * 100))
    if used <= 0:
        return Content.assemble((f"0 / {_fmt_tokens(window)}", "$text-muted"))
    return Content.assemble(
        (_fmt_tokens(used), "$foreground"),
        (f" / {_fmt_tokens(window)}", "$text-muted"),
        (f"  {pct}%", _context_accent(ratio)),
    )


@dataclass
class _TurnWidgets:
    """Widgets belonging to a single in-flight assistant turn."""

    container: Vertical
    gutter: Static
    stream: Vertical
    body: ShunyaMarkdown | None
    thought: Static
    meta: Static
    tool_cards: list[ToolCallCard] = field(default_factory=list)
    active_cards: dict[str, deque[ToolCallCard]] = field(default_factory=dict)


@dataclass
class _Turn:
    """Mutable state for a single in-flight assistant turn."""

    widgets: _TurnWidgets
    start: float
    first_token: float | None = None
    phase: str = "thinking"
    step_text: str = ""
    total_text: str = ""
    buffer: list[str] = field(default_factory=list)


class ShunyaApp(App[None]):
    """Full-screen minimal chat TUI backed by an AgentSession."""

    TITLE = "shunya"
    SUB_TITLE = "coding agent harness"

    CSS = """
    Screen {
        layout: vertical;
        align-horizontal: center;
        background: $background;
    }

    #shell {
        width: 100%;
        height: 100%;
        padding: 0;
        layout: vertical;
        background: $background;
    }

    /* ── Conversation box ────────────────────────────────────── */
    #chat-panel {
        width: 100%;
        height: 1fr;
        layout: vertical;
        background: $panel;
        border: solid $shunya-prompt-border;
    }

    #chat-header {
        height: 2;
        width: 100%;
        padding: 0 2;
        align-vertical: middle;
        background: transparent;
        border-bottom: solid $shunya-rule;
    }

    #header-workspace {
        width: 1fr;
        height: 1;
    }

    #header-context {
        width: auto;
        height: 1;
    }

    /* ── Transcript ──────────────────────────────────────────── */
    #transcript {
        height: 1fr;
        padding: 1 2;
        scrollbar-size-vertical: 1;
        scrollbar-background: transparent;
        scrollbar-color: $foreground 15%;
        scrollbar-color-hover: $foreground 30%;
        scrollbar-color-active: $foreground 60%;
    }

    .user-message {
        height: auto;
        margin: 1 0 0 0;
        padding: 1 2;
        background: $shunya-user-bg;
    }

    .user-text {
        width: 1fr;
        height: auto;
        color: $foreground;
    }

    .timestamp {
        width: auto;
        height: auto;
        color: $text-muted;
        margin: 0 0 0 2;
    }

    .assistant-message {
        height: auto;
        margin: 1 0 0 0;
        padding: 1 2;
        background: $shunya-assistant-bg;
    }

    .assistant-row {
        height: auto;
        width: 100%;
    }

    .assistant-gutter {
        width: 3;
        height: 1;
        color: $text-muted;
    }

    .assistant-content {
        width: 1fr;
        height: auto;
    }

    .assistant-stream {
        width: 1fr;
        height: auto;
    }

    .thought {
        width: 1fr;
        height: 1;
        color: $text-muted;
    }

    .assistant-body {
        height: auto;
        padding: 0;
        background: transparent;
        color: $foreground 92%;
    }

    .turn-notice {
        width: 1fr;
        height: auto;
        margin: 1 0 0 0;
        color: $warning;
    }

    .system-notice {
        height: auto;
        margin: 1 0 0 0;
        padding: 1 2;
        background: transparent;
        border-left: solid $shunya-rule;
        color: $text-muted;
    }

    .assistant-meta {
        width: 100%;
        height: 1;
        margin: 1 0 0 0;
        color: $text-muted;
    }

    .error-message {
        height: auto;
        margin: 1 0 0 0;
        padding: 1 2 1 0;
        background: $error 8%;
        border-left: solid $error;
    }

    .error-glyph {
        width: 2;
        height: 1;
        color: $error;
    }

    .error-text {
        width: 1fr;
        height: auto;
        color: $error;
    }

    .hidden {
        display: none;
    }

    /* ── Markdown ────────────────────────────────────────────── */
    ShunyaMarkdown {
        color: $foreground 90%;
        padding: 0;
        background: transparent;
    }

    ShunyaMarkdown MarkdownHeader {
        margin: 1 0 1 0;
    }

    ShunyaMarkdown MarkdownH1 {
        content-align: left top;
        text-style: bold;
        border-bottom: solid $shunya-rule;
    }

    ShunyaMarkdown MarkdownH2 {
        content-align: left top;
        margin: 1 0 0 0;
        text-style: bold;
        color: $foreground;
    }

    ShunyaMarkdown MarkdownH3 {
        content-align: left top;
        margin: 1 0 0 0;
        text-style: bold;
        color: $foreground 85%;
    }

    ShunyaMarkdown > MarkdownParagraph {
        margin: 0 0 1 0;
    }

    ShunyaMarkdown MarkdownListItem MarkdownParagraph {
        margin: 0;
    }

    ShunyaMarkdown MarkdownBulletList {
        margin: 0 0 1 0;
    }

    ShunyaMarkdown MarkdownBullet {
        color: $text-muted;
    }

    ShunyaMarkdown MarkdownBlockQuote {
        background: transparent;
        color: $text-muted;
        border-left: solid $shunya-quote-rule;
        margin: 1 0;
        padding: 0 2;
    }

    ShunyaMarkdown MarkdownBlockQuote MarkdownParagraph {
        margin: 0;
    }

    ShunyaMarkdown MarkdownHorizontalRule {
        width: 100%;
        height: 1;
        padding-top: 0;
        margin: 1 0;
        border-bottom: solid $shunya-rule;
    }

    ShunyaMarkdown MarkdownBlock:dark > .code_inline {
        background: $shunya-inline-code-bg;
        color: $shunya-code-fg;
    }

    ShunyaMarkdown MarkdownBlock:light > .code_inline {
        background: $foreground 7%;
        color: $primary;
    }

    ShunyaMarkdown MarkdownTable {
        width: 1fr;
        margin: 1 0;
        border: none;
        background: $shunya-assistant-bg;
    }

    ShunyaMarkdown MarkdownTableContent {
        keyline: thin $shunya-rule;
    }

    ShunyaMarkdown MarkdownTableContent > .header {
        color: $text-secondary;
    }

    /* ── Turn status ─────────────────────────────────────────── */
    #turn-status {
        height: 2;
        padding: 0 2;
        margin: 0;
        align-vertical: middle;
        display: none;
        border-top: solid $shunya-rule;
    }

    #turn-left {
        width: 1fr;
        height: 1;
    }

    #turn-right {
        width: auto;
        height: 1;
    }

    /* ── Input box ───────────────────────────────────────────── */
    #input-panel {
        width: 100%;
        height: 3;
        margin: 1 0 0 0;
        padding: 0 2;
        align-vertical: middle;
        background: $panel;
        border: solid $shunya-prompt-border;
        border-subtitle-color: $text-muted;
        border-subtitle-align: right;
        transition: border 0.15s in_out_cubic;
    }

    #input-panel:focus-within {
        background: $panel;
        border: solid $shunya-prompt-border-active;
    }

    Screen.theme-native-accent #input-panel {
        border: solid $shunya-prompt-border;
    }

    Screen.theme-native-accent #input-panel:focus-within {
        border: solid $primary;
    }

    #input-panel.busy {
        background: $panel;
        border: solid $shunya-prompt-border;
    }

    #prompt {
        width: 1fr;
        height: 1;
        border: none;
        padding: 0;
        background: transparent;
        color: $foreground;
    }

    #prompt > .input--cursor {
        background: $foreground 80%;
        color: $background;
    }

    /* ── Narrow terminals ────────────────────────────────────── */
    Screen.narrow #header-workspace {
        display: none;
    }

    Screen.narrow .timestamp {
        display: none;
    }
    """

    BINDINGS = [
        ("ctrl+c", "cancel_or_quit", "Cancel"),
        ("escape", "cancel_turn", "Stop"),
        ("ctrl+l", "clear", "Clear"),
        ("ctrl+q", "quit", "Quit"),
    ]

    def __init__(
        self,
        session: AgentSession,
        *,
        theme: str = DEFAULT_THEME_NAME,
        context_window: int = DEFAULT_CONTEXT_WINDOW,
        resume_tool_meta: dict[str, deque[ToolReplayMeta]] | None = None,
    ) -> None:
        super().__init__()
        self.session = session
        self._turn: _Turn | None = None
        self._worker: Worker[None] | None = None
        self._approval_future: asyncio.Future[ApprovalDecision] | None = None
        self._event_queue: deque[AgentEvent] = deque()
        self._event_lock = asyncio.Lock()
        self._flush_lock = asyncio.Lock()
        self._draining_events = False
        self._spinner_index = 0
        self._requested_theme = theme
        self._shunya_themes: list[str] = [DEFAULT_THEME.name]
        self._known_models: list[str] = list(
            dict.fromkeys([session.model, DEFAULT_MODEL])
        )
        self._context_window = context_window
        self._resume_tool_meta = resume_tool_meta or {}
        self._picker_mode: (
            Literal[
                "settings",
                "settings:permissions",
                "settings:theme",
                "resume",
                "model",
            ]
            | None
        ) = None
        self._history: list[str] = []
        self._history_index: int | None = None
        self._history_draft = ""

    @property
    def _busy(self) -> bool:
        return self._turn is not None

    def get_theme_variable_defaults(self) -> dict[str, str]:
        return dict(THEME_VARIABLE_DEFAULTS)

    def _header_workspace_label(self) -> Content:
        return Content.assemble((_short_cwd(self.session.cwd), "$text-muted"))

    def _sync_theme_accent_class(self) -> None:
        theme = self.current_theme
        has_custom_border = (
            theme.name == DEFAULT_THEME.name
            or "shunya-prompt-border-active" in theme.variables
        )
        self.screen.set_class(not has_custom_border, "theme-native-accent")

    def _render_chrome(self) -> None:
        self._sync_theme_accent_class()
        self.query_one("#header-workspace", Static).update(
            self._header_workspace_label()
        )
        input_panel = self.query_one("#input-panel", Horizontal)
        input_panel.border_subtitle = self.session.model
        self._update_context_usage()

    def compose(self) -> ComposeResult:
        with Vertical(id="shell"):
            with Vertical(id="chat-panel"):
                with Horizontal(id="chat-header"):
                    yield Static(id="header-workspace")
                    yield Static(id="header-context")
                yield VerticalScroll(id="transcript")
                with Horizontal(id="turn-status"):
                    yield Static(id="turn-left")
                    yield Static(id="turn-right")
            yield ApprovalBar(id="approval-bar", classes="hidden")
            yield UsagePanel(id="usage-panel", classes="hidden")
            yield OptionPicker(id="option-picker", classes="hidden")
            yield SlashMenu(id="slash-menu", classes="hidden")
            with Horizontal(id="input-panel"):
                yield Input(id="prompt")

    async def on_mount(self) -> None:
        self.register_theme(DEFAULT_THEME)
        self._shunya_themes = [DEFAULT_THEME.name]
        for theme in _discover_themes().values():
            self.register_theme(theme)
            if theme.name not in self._shunya_themes:
                self._shunya_themes.append(theme.name)

        requested = self._requested_theme
        if requested.endswith(".toml") or os.sep in requested:
            theme = _theme_from_file(Path(requested).expanduser())
            if theme is not None:
                self.register_theme(theme)
                if theme.name not in self._shunya_themes:
                    self._shunya_themes.append(theme.name)
                requested = theme.name
        self.theme = (
            requested if requested in self._shunya_themes else DEFAULT_THEME.name
        )

        self._render_chrome()
        await self._replay_history()
        self.query_one("#prompt", Input).focus()
        self.set_interval(FLUSH_INTERVAL, self._flush_stream)
        self.set_interval(0.1, self._tick)

    async def _replay_history(self) -> None:
        """Mount resumed conversation messages and collapsed tool cards."""
        if len(self.session.messages) <= 1:
            return
        transcript = self.query_one("#transcript", VerticalScroll)
        active_stream: Vertical | None = None
        pending_commands: dict[str, deque[str]] = {}
        meta_queues: dict[str, deque[ToolReplayMeta]] = {
            cid: deque(items) for cid, items in self._resume_tool_meta.items()
        }

        for msg in self.session.messages:
            role = msg.get("role")
            if role == "system":
                continue
            if role == "user":
                active_stream = None
                content = msg.get("content")
                text = content if isinstance(content, str) else ""
                if text and (not self._history or self._history[-1] != text):
                    self._history.append(text)
                await transcript.mount(
                    Horizontal(
                        Static(text, markup=False, classes="user-text"),
                        classes="user-message",
                    )
                )
            elif role == "assistant":
                if active_stream is None:
                    active_stream = Vertical(classes="assistant-stream")
                    await transcript.mount(
                        Vertical(
                            Horizontal(
                                Static(" ", classes="assistant-gutter"),
                                Vertical(active_stream, classes="assistant-content"),
                                classes="assistant-row",
                            ),
                            classes="assistant-message",
                        )
                    )
                content = msg.get("content")
                if isinstance(content, str) and content:
                    await active_stream.mount(
                        ShunyaMarkdown(content, classes="assistant-body")
                    )
                for tc in msg.get("tool_calls") or []:
                    if not isinstance(tc, dict):
                        continue
                    cid = str(tc.get("id") or "")
                    fn = tc.get("function") or {}
                    cmd = str(fn.get("name") or "bash")
                    raw_args = fn.get("arguments")
                    if isinstance(raw_args, str) and raw_args.strip():
                        with suppress(json.JSONDecodeError, TypeError):
                            parsed = json.loads(raw_args)
                            if isinstance(parsed, dict) and isinstance(
                                parsed.get("command"), str
                            ):
                                cmd = parsed["command"]
                    pending_commands.setdefault(cid, deque()).append(cmd)
            elif role == "tool":
                if active_stream is None:
                    active_stream = Vertical(classes="assistant-stream")
                    await transcript.mount(
                        Vertical(
                            Horizontal(
                                Static(" ", classes="assistant-gutter"),
                                Vertical(active_stream, classes="assistant-content"),
                                classes="assistant-row",
                            ),
                            classes="assistant-message",
                        )
                    )
                cid = str(msg.get("tool_call_id") or "")
                output = msg.get("content")
                out_text = output if isinstance(output, str) else ""
                meta_q = meta_queues.get(cid)
                meta = meta_q.popleft() if meta_q else None
                cmd_q = pending_commands.get(cid)
                fallback_cmd = cmd_q.popleft() if cmd_q else "bash"
                cmd = meta.command if meta is not None and meta.command else fallback_cmd
                result = ToolResult(
                    output=out_text,
                    is_error=meta.is_error if meta is not None else False,
                    exit_code=meta.exit_code if meta is not None else None,
                )
                duration_s = meta.duration_s if meta is not None else 0.0
                card = ToolCallCard(cmd)
                await active_stream.mount(card)
                card.finish(result, duration_s)

        self._resume_tool_meta = {}
        self._update_context_usage()
        self._scroll_to_bottom(force=True)

    def watch_theme(self, theme_name: str) -> None:
        if self.is_mounted:
            self.call_after_refresh(self._render_chrome)

    def on_resize(self, event: events.Resize) -> None:
        self.screen.set_class(event.size.width < 84, "narrow")
        if self.is_mounted:
            self._render_chrome()

    async def on_key(self, event: events.Key) -> None:
        if self._approval_future is not None and not self._approval_future.done():
            key = event.key
            if key == "y":
                self._resolve_approval("allow_once")
                event.stop()
                event.prevent_default()
            elif key == "a":
                self._resolve_approval("allow_session")
                event.stop()
                event.prevent_default()
            elif key in ("n", "escape"):
                self._resolve_approval("deny")
                event.stop()
                event.prevent_default()
            return

        usage_panel = self.query_one("#usage-panel", UsagePanel)
        if usage_panel.is_open and event.key in ("escape", "enter"):
            usage_panel.hide()
            event.stop()
            event.prevent_default()
            return

        picker = self.query_one("#option-picker", OptionPicker)
        if picker.is_open:
            key = event.key
            if key == "up":
                picker.move(-1)
                event.stop()
                event.prevent_default()
            elif key == "down":
                picker.move(1)
                event.stop()
                event.prevent_default()
            elif key == "enter":
                opt = picker.selected()
                event.stop()
                event.prevent_default()
                if opt is not None:
                    await self._handle_picker_select(opt.id)
            elif key == "escape":
                event.stop()
                event.prevent_default()
                await self._handle_picker_cancel()
            return

        menu = self.query_one("#slash-menu", SlashMenu)
        if menu.is_open:
            key = event.key
            if key == "up":
                menu.move(-1)
                event.stop()
                event.prevent_default()
                return
            if key == "down":
                menu.move(1)
                event.stop()
                event.prevent_default()
                return
            if key == "tab":
                spec = menu.selected()
                if spec is not None:
                    prompt_input = self.query_one("#prompt", Input)
                    prompt_input.value = f"/{spec.name}" + (
                        " " if spec.takes_args else ""
                    )
                    prompt_input.cursor_position = len(prompt_input.value)
                    if spec.takes_args:
                        menu.hide()
                event.stop()
                event.prevent_default()
                return
            if key == "enter":
                spec = menu.selected()
                if spec is not None:
                    prompt_input = self.query_one("#prompt", Input)
                    self._record_history(prompt_input.value.strip())
                    prompt_input.value = ""
                    menu.hide()
                    event.stop()
                    event.prevent_default()
                    await self._execute_slash_command(spec.name, [])
                return
            if key == "escape":
                menu.hide()
                event.stop()
                event.prevent_default()
                return

        if self._busy or not self._history:
            return
        prompt_input = self.query_one("#prompt", Input)
        if self.focused is not prompt_input:
            return

        if event.key == "up":
            if self._history_index is None:
                self._history_draft = prompt_input.value
                self._history_index = len(self._history) - 1
            elif self._history_index > 0:
                self._history_index -= 1
            else:
                return
            prompt_input.value = self._history[self._history_index]
            prompt_input.cursor_position = len(prompt_input.value)
            event.prevent_default()
        elif event.key == "down":
            if self._history_index is None:
                return
            if self._history_index < len(self._history) - 1:
                self._history_index += 1
                prompt_input.value = self._history[self._history_index]
            else:
                self._history_index = None
                prompt_input.value = self._history_draft
            prompt_input.cursor_position = len(prompt_input.value)
            event.prevent_default()

    def _record_history(self, prompt: str) -> None:
        if prompt and (not self._history or self._history[-1] != prompt):
            self._history.append(prompt)
        self._history_index = None
        self._history_draft = ""

    async def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id != "prompt":
            return
        menu = self.query_one("#slash-menu", SlashMenu)
        val = event.value
        if val:
            self.query_one("#usage-panel", UsagePanel).hide()
        if (
            self._busy
            or self._picker_mode is not None
            or not val.startswith("/")
            or " " in val
        ):
            menu.hide()
            return
        await menu.set_items(match_commands(val[1:]))

    async def on_slash_menu_picked(self, event: SlashMenu.Picked) -> None:
        prompt_input = self.query_one("#prompt", Input)
        self._record_history(f"/{event.spec.name}")
        prompt_input.value = ""
        self.query_one("#slash-menu", SlashMenu).hide()
        prompt_input.focus()
        await self._execute_slash_command(event.spec.name, [])

    async def on_option_picker_selected(self, event: OptionPicker.Selected) -> None:
        await self._handle_picker_select(event.option_id)

    def on_usage_panel_closed(self, event: UsagePanel.Closed) -> None:
        self.query_one("#usage-panel", UsagePanel).hide()
        self.query_one("#prompt", Input).focus()

    async def _post_notice(self, text: str) -> None:
        transcript = self.query_one("#transcript", VerticalScroll)
        await transcript.mount(Static(text, markup=False, classes="system-notice"))
        self._scroll_to_bottom(force=True)

    def _close_picker(self) -> None:
        self._picker_mode = None
        self.query_one("#option-picker", OptionPicker).hide()
        prompt_input = self.query_one("#prompt", Input)
        prompt_input.focus()

    def _session_store(self) -> SessionStore:
        if self.session.store is not None:
            return SessionStore(self.session.store.directory)
        return SessionStore()

    async def _open_settings_picker(self) -> None:
        self._picker_mode = "settings"
        options = [
            PickerOption(
                id="permissions",
                label="permissions",
                meta=self.session.permissions.mode,
            ),
            PickerOption(
                id="theme",
                label="theme",
                meta=self.theme,
            ),
        ]
        await self.query_one("#option-picker", OptionPicker).show_options(
            "settings",
            options,
            hint="↑/↓ move · enter open · esc close",
        )

    async def _open_permissions_picker(self) -> None:
        self._picker_mode = "settings:permissions"
        current = self.session.permissions.mode
        options = [
            PickerOption(
                id="ask",
                label="ask",
                meta="prompt before each bash command",
                active=(current == "ask"),
            ),
            PickerOption(
                id="auto",
                label="auto",
                meta="run bash commands without prompting",
                active=(current == "auto"),
            ),
        ]
        await self.query_one("#option-picker", OptionPicker).show_options(
            "settings · permissions",
            options,
            hint="↑/↓ move · enter select · esc back",
        )

    async def _open_theme_picker(self) -> None:
        self._picker_mode = "settings:theme"
        names = [DEFAULT_THEME.name] + sorted(
            n for n in self._shunya_themes if n != DEFAULT_THEME.name
        )
        options = [
            PickerOption(
                id=name,
                label=name,
                active=(name == self.theme),
            )
            for name in names
        ]
        await self.query_one("#option-picker", OptionPicker).show_options(
            "settings · theme",
            options,
            hint="↑/↓ move · enter select · esc back",
        )

    async def _open_model_picker(self) -> None:
        if self.session.model not in self._known_models:
            self._known_models.append(self.session.model)
        self._picker_mode = "model"
        options = [
            PickerOption(
                id=name,
                label=name,
                active=(name == self.session.model),
            )
            for name in self._known_models
        ]
        await self.query_one("#option-picker", OptionPicker).show_options(
            "model",
            options,
            hint="↑/↓ move · enter select · esc close",
        )

    async def _open_resume_picker(self) -> None:
        store = self._session_store()
        sessions = store.list_sessions(cwd=self.session.cwd, limit=20)
        title = "resume session"
        if not sessions:
            sessions = store.list_sessions(cwd=None, limit=20)
            title = "resume session (all directories)"
        if not sessions:
            await self._post_notice("No saved sessions found.")
            return
        current_id = self.session.store.session_id if self.session.store else None
        self._picker_mode = "resume"
        options = [
            PickerOption(
                id=s.id,
                label=f"{s.id}  {s.title}",
                meta=s.updated_at[:16].replace("T", " ") if s.updated_at else "",
                active=(s.id == current_id),
            )
            for s in sessions
        ]
        await self.query_one("#option-picker", OptionPicker).show_options(
            title,
            options,
            hint="↑/↓ move · enter resume · esc close",
        )

    async def _handle_picker_cancel(self) -> None:
        if self._picker_mode in ("settings:permissions", "settings:theme"):
            await self._open_settings_picker()
        else:
            self._close_picker()

    async def _handle_picker_select(self, option_id: str) -> None:
        mode = self._picker_mode
        if mode == "settings":
            if option_id == "permissions":
                await self._open_permissions_picker()
            elif option_id == "theme":
                await self._open_theme_picker()
            return

        if mode == "settings:permissions":
            parsed = parse_permission_mode(option_id)
            if parsed is not None:
                self.session.permissions.mode = parsed
                self._close_picker()
            return

        if mode == "settings:theme":
            if option_id in self._shunya_themes:
                self.theme = option_id
                self._close_picker()
            return

        if mode == "model":
            self.session.model = option_id
            self._render_chrome()
            self._close_picker()
            return

        if mode == "resume":
            self._close_picker()
            await self._resume_session(option_id)

    async def _resume_session(self, ref: str) -> None:
        store = self._session_store()
        try:
            loaded = store.load(ref)
        except SessionError as exc:
            await self._post_notice(str(exc))
            return

        active_store = self.session.store
        self.session = AgentSession.from_loaded(
            loaded,
            client=self.session.client,
            model=loaded.model or self.session.model,
            cwd=self.session.cwd,
            tools_enabled=self.session.tools_enabled,
            permissions=self.session.permissions,
            max_turns=self.session.max_turns,
            store=active_store,
        )
        self._history = []
        self._history_index = None
        self._history_draft = ""
        self._resume_tool_meta = loaded.tool_meta
        await self.query_one("#transcript", VerticalScroll).remove_children()
        self._render_chrome()
        await self._replay_history()

    async def _execute_slash_command(self, name: str, args: list[str]) -> None:
        if name == "new":
            self.action_clear()
            return
        if name == "exit":
            self.exit()
            return
        if name == "usage":
            self.query_one("#usage-panel", UsagePanel).show_usage(
                self.session, self._context_window
            )
            return
        if name == "model":
            if not args:
                await self._open_model_picker()
                return
            new_model = " ".join(args).strip()
            if not new_model:
                await self._post_notice("Usage: /model <name>")
                return
            self.session.model = new_model
            if new_model not in self._known_models:
                self._known_models.append(new_model)
            self._render_chrome()
            return
        if name == "resume":
            if not args:
                await self._open_resume_picker()
                return
            await self._resume_session(args[0])
            return
        if name == "settings":
            if not args:
                await self._open_settings_picker()
                return
            key = args[0].lower()
            if key == "permissions":
                if len(args) < 2:
                    await self._open_permissions_picker()
                    return
                parsed = parse_permission_mode(args[1])
                if parsed is None:
                    await self._post_notice("Usage: /settings permissions ask|auto")
                    return
                self.session.permissions.mode = parsed
                return
            if key == "theme":
                if len(args) < 2:
                    await self._open_theme_picker()
                    return
                target = args[1]
                if target not in self._shunya_themes:
                    await self._post_notice(f"Unknown theme: {target}")
                    return
                self.theme = target
                return
            await self._post_notice(
                f"Unknown setting: {key} (available: permissions, theme)"
            )
            return
        await self._post_notice(f"Unknown command: /{name}")

    async def on_input_submitted(self, event: Input.Submitted) -> None:
        prompt = event.value.strip()
        if self._busy:
            return
        if not prompt:
            event.input.value = ""
            return

        parsed = parse_slash_command(prompt)
        if parsed is not None:
            self._record_history(prompt)
            event.input.value = ""
            self.query_one("#slash-menu", SlashMenu).hide()
            await self._execute_slash_command(parsed[0], parsed[1])
            return

        self._record_history(prompt)
        self.query_one("#slash-menu", SlashMenu).hide()

        event.input.value = ""
        event.input.disabled = True
        self.query_one("#input-panel", Horizontal).add_class("busy")

        transcript = self.query_one("#transcript", VerticalScroll)
        await transcript.mount(
            Horizontal(
                Static(prompt, markup=False, classes="user-text"),
                Static(_now_str(), classes="timestamp"),
                classes="user-message",
            )
        )

        gutter = Static("◌", classes="assistant-gutter")
        thought = Static(
            _shimmer("thinking…", 0, "$primary", "$text-muted"),
            classes="thought",
        )
        body = ShunyaMarkdown("", classes="assistant-body hidden")
        stream = Vertical(body, classes="assistant-stream")
        meta = Static("", classes="assistant-meta hidden")
        container = Vertical(
            Horizontal(
                gutter,
                Vertical(thought, stream, meta, classes="assistant-content"),
                classes="assistant-row",
            ),
            classes="assistant-message",
        )
        await transcript.mount(container)

        self._turn = _Turn(
            widgets=_TurnWidgets(
                container=container,
                gutter=gutter,
                stream=stream,
                body=body,
                thought=thought,
                meta=meta,
            ),
            start=time.monotonic(),
        )
        self._show_turn_status(True)
        self._scroll_to_bottom(force=True)
        self._update_context_usage()

        self._worker = self._run_turn(prompt)

    @work(exclusive=True, group="chat")
    async def _run_turn(self, prompt: str) -> None:
        try:
            await self.session.ask(
                prompt,
                on_delta=self._on_delta,
                on_event=self._on_agent_event,
                confirm_command=self._confirm_command,
            )
        except asyncio.CancelledError:
            await self._cancel_turn()
            raise
        except Exception as exc:  # noqa: BLE001 - surface any failure in the UI
            await self._fail_turn(str(exc))
        else:
            await self._finish_turn()

    def _on_delta(self, chunk: str) -> None:
        # Runs on the event loop; the interval timer flushes the buffer.
        turn = self._turn
        if turn is None:
            return
        if turn.first_token is None:
            turn.first_token = time.monotonic()
            turn.widgets.thought.add_class("hidden")
            turn.widgets.gutter.update("·")
        turn.phase = "writing"
        turn.buffer.append(chunk)

    def _on_agent_event(self, event: AgentEvent) -> None:
        self._event_queue.append(event)
        if not self._draining_events:
            self._draining_events = True
            self.call_later(self._drain_events)

    async def _drain_events(self) -> None:
        async with self._event_lock:
            try:
                while self._event_queue:
                    event = self._event_queue.popleft()
                    if isinstance(event, ToolCallStarted):
                        await self._handle_tool_started(event)
                    elif isinstance(event, ToolCallFinished):
                        await self._handle_tool_finished(event)
                    elif isinstance(event, MaxTurnsReached):
                        await self._handle_max_turns(event)
            finally:
                self._draining_events = False

    async def _handle_tool_started(self, event: ToolCallStarted) -> None:
        turn = self._turn
        if turn is None:
            return
        await self._flush_stream()
        turn.widgets.thought.add_class("hidden")
        turn.widgets.gutter.update("·")
        turn.widgets.body = None
        turn.step_text = ""
        turn.phase = "running bash"
        card = ToolCallCard(event.command)
        turn.widgets.tool_cards.append(card)
        turn.widgets.active_cards.setdefault(event.call_id, deque()).append(card)
        await turn.widgets.stream.mount(card)
        self._scroll_to_bottom()

    async def _handle_tool_finished(self, event: ToolCallFinished) -> None:
        turn = self._turn
        if turn is None:
            return
        await self._flush_stream()
        turn.widgets.thought.add_class("hidden")
        turn.widgets.gutter.update("·")
        pending = turn.widgets.active_cards.get(event.call_id)
        if pending:
            card = pending.popleft()
            if not pending:
                del turn.widgets.active_cards[event.call_id]
        else:
            turn.widgets.body = None
            turn.step_text = ""
            card = ToolCallCard(event.command)
            turn.widgets.tool_cards.append(card)
            await turn.widgets.stream.mount(card)
        card.finish(event.result, event.duration_s)
        turn.phase = "thinking"
        self._update_context_usage()
        self._scroll_to_bottom()

    async def _handle_max_turns(self, event: MaxTurnsReached) -> None:
        turn = self._turn
        if turn is None:
            return
        await self._flush_stream()
        await turn.widgets.stream.mount(
            Static(
                f"Reached max turns ({event.limit}).",
                markup=False,
                classes="turn-notice",
            )
        )
        self._scroll_to_bottom()

    async def _confirm_command(self, req: ApprovalRequest) -> ApprovalDecision:
        turn = self._turn
        if turn is not None:
            await self._flush_stream()
            turn.phase = "waiting for approval"
        bar = self.query_one("#approval-bar", ApprovalBar)
        bar.show_request(req)
        self._scroll_to_bottom(force=True)
        future: asyncio.Future[ApprovalDecision] = (
            asyncio.get_running_loop().create_future()
        )
        self._approval_future = future
        try:
            return await future
        finally:
            if self._approval_future is future:
                self._approval_future = None
            bar.hide()
            if turn is not None and turn.phase == "waiting for approval":
                turn.phase = "thinking"

    def _resolve_approval(self, decision: ApprovalDecision) -> None:
        future = self._approval_future
        if future is not None and not future.done():
            future.set_result(decision)

    def on_approval_bar_resolved(self, event: ApprovalBar.Resolved) -> None:
        self._resolve_approval(event.decision)

    async def _flush_stream(self) -> None:
        async with self._flush_lock:
            turn = self._turn
            if turn is None or not turn.buffer:
                return
            chunk = "".join(turn.buffer)
            turn.buffer.clear()
            turn.step_text += chunk
            turn.total_text += chunk
            body = turn.widgets.body
            if body is None:
                body = ShunyaMarkdown(turn.step_text, classes="assistant-body")
                turn.widgets.body = body
                await turn.widgets.stream.mount(body)
            else:
                body.remove_class("hidden")
                body.update(turn.step_text)
            self._scroll_to_bottom()

    async def _finish_turn(self) -> None:
        try:
            await self._drain_events()
            turn = self._turn
            if turn is None:
                return
            await self._flush_stream()
            elapsed = time.monotonic() - turn.start
            turn.widgets.thought.add_class("hidden")
            turn.widgets.gutter.update(" ")
            parts = [_fmt_elapsed_precise(elapsed)]
            out_tok = self.session.last_turn_usage.completion_tokens
            if out_tok > 0:
                parts.append(f"{_fmt_tokens(out_tok)} tok")
            turn.widgets.meta.update(Content.assemble(("  ·  ".join(parts), "$text-muted")))
            turn.widgets.meta.remove_class("hidden")
            self._scroll_to_bottom()
        finally:
            self._reset_turn_state()
            self._update_context_usage()

    async def _cancel_turn(self) -> None:
        try:
            await self._drain_events()
            turn = self._turn
            if turn is None:
                return
            await self._flush_stream()
            if not turn.total_text and not turn.widgets.tool_cards:
                await turn.widgets.container.remove()
            else:
                turn.widgets.thought.add_class("hidden")
                turn.widgets.gutter.update(" ")
                turn.widgets.meta.update(Content.assemble(("cancelled", "$text-muted")))
                turn.widgets.meta.remove_class("hidden")
            self._scroll_to_bottom()
        finally:
            self._reset_turn_state()
            self._update_context_usage()

    async def _fail_turn(self, error: str) -> None:
        try:
            await self._drain_events()
            turn = self._turn
            if turn is None:
                return
            await self._flush_stream()
            if not turn.widgets.tool_cards:
                await turn.widgets.container.remove()
            else:
                turn.widgets.thought.add_class("hidden")
                turn.widgets.gutter.update(" ")
                turn.widgets.meta.update(Content.assemble(("failed", "$error")))
                turn.widgets.meta.remove_class("hidden")
            await self.query_one("#transcript", VerticalScroll).mount(
                Horizontal(
                    Static("×", classes="error-glyph"),
                    Static(error, markup=False, classes="error-text"),
                    classes="error-message",
                )
            )
            self._scroll_to_bottom()
        finally:
            self._reset_turn_state()
            self._update_context_usage()

    def _reset_turn_state(self) -> None:
        self._turn = None
        self._worker = None
        self._event_queue.clear()
        self._draining_events = False
        if self._approval_future is not None and not self._approval_future.done():
            self._approval_future.cancel()
        self._approval_future = None
        self.query_one("#approval-bar", ApprovalBar).hide()
        self._show_turn_status(False)
        self.query_one("#input-panel", Horizontal).remove_class("busy")
        prompt_input = self.query_one("#prompt", Input)
        prompt_input.disabled = False
        prompt_input.focus()

    def _show_turn_status(self, visible: bool) -> None:
        self.query_one("#turn-status", Horizontal).styles.display = (
            "block" if visible else "none"
        )

    def _tick(self) -> None:
        turn = self._turn
        if turn is None:
            return
        self._spinner_index = (self._spinner_index + 1) % len(SPINNER_FRAMES)
        frame = SPINNER_FRAMES[self._spinner_index]
        elapsed = time.monotonic() - turn.start
        turn_est_tokens = len(turn.total_text) // 4
        step_est_tokens = len(turn.step_text) // 4
        if turn.first_token is None and not turn.widgets.tool_cards:
            turn.widgets.thought.update(
                _shimmer("thinking…", self._spinner_index, "$primary", "$text-muted")
            )
        phase = turn.phase

        self.query_one("#turn-left", Static).update(
            Content.assemble((f"{frame} ", "$primary"), (phase, "$text-muted"))
        )

        right_parts: list[tuple[str, str]] = [(_fmt_elapsed(elapsed), "$text-muted")]
        if turn_est_tokens > 0:
            right_parts.append((f"  {_fmt_tokens(turn_est_tokens)} tok", "$text-muted"))
        right_parts.append(("   esc stop", "$text-muted"))
        self.query_one("#turn-right", Static).update(Content.assemble(*right_parts))

        self._update_context_usage(extra=step_est_tokens)

    def _update_context_usage(self, extra: int = 0) -> None:
        last = self.session.last_usage
        used = last.prompt_tokens + last.completion_tokens + extra
        self.query_one("#header-context", Static).update(
            _context_readout(used=used, window=self._context_window)
        )

    def _scroll_to_bottom(self, *, force: bool = False) -> None:
        transcript = self.query_one("#transcript", VerticalScroll)
        if force or (transcript.max_scroll_y - transcript.scroll_y) <= 3:
            transcript.scroll_end(animate=False)

    def action_cancel_turn(self) -> None:
        if self._busy and self._worker is not None:
            self._worker.cancel()

    def action_cancel_or_quit(self) -> None:
        if self._busy and self._worker is not None:
            self._worker.cancel()
        else:
            self.exit()

    def action_clear(self) -> None:
        if self._busy:
            return
        self.query_one("#slash-menu", SlashMenu).hide()
        self.query_one("#usage-panel", UsagePanel).hide()
        self._close_picker()
        self.query_one("#transcript", VerticalScroll).remove_children()
        self.session.reset()
        self._reset_turn_state()
        self._update_context_usage()


async def run_tui(
    session: AgentSession,
    *,
    theme: str = DEFAULT_THEME_NAME,
    context_window: int = DEFAULT_CONTEXT_WINDOW,
    resume_tool_meta: dict[str, deque[ToolReplayMeta]] | None = None,
) -> int:
    """Launch the Textual TUI for the given session."""
    await ShunyaApp(
        session,
        theme=theme,
        context_window=context_window,
        resume_tool_meta=resume_tool_meta,
    ).run_async()
    return 0
