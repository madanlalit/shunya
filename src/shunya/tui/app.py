"""Textual TUI for shunya."""

from __future__ import annotations

import asyncio
import json
import os
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from contextlib import suppress
from typing import Literal

from textual import events, work
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.content import Content
from textual.widgets import Rule, Static, TextArea
from textual.worker import Worker

from shunya.config import (
    ConfigError,
    DEFAULT_CONTEXT_WINDOW,
    DEFAULT_LOGO,
    DEFAULT_MODEL,
    DEFAULT_REASONING_EFFORT_CHOICES,
    DEFAULT_THEME as DEFAULT_THEME_NAME,
    delete_config_key,
    save_config_value,
)
from shunya.core.agent import (
    AgentEvent,
    AgentSession,
    CompactionFailed,
    CompactionFinished,
    CompactionStarted,
    MaxTurnsReached,
    RequestRetrying,
    ToolCallFinished,
    ToolCallStarted,
)
from shunya.core.client import APIError
from shunya.core.compaction import extract_compaction_summary
from shunya.core.commands import (
    match_commands,
    parse_permission_mode,
    parse_slash_command,
)
from shunya.core.models import (
    ModelInfo,
    is_cache_stale,
    load_model_catalog,
    resolve_reasoning_effort,
    save_model_cache,
)
from shunya.core.permissions import ApprovalDecision, ApprovalRequest
from shunya.core.sessions import SessionError, SessionStore, ToolReplayMeta
from shunya.core.tools import ToolResult
from shunya.tui.format import (
    fmt_elapsed,
    fmt_tokens,
    short_cwd,
)
from shunya.tui.markdown import ShunyaMarkdown
from shunya.tui.themes import (
    DEFAULT_THEME,
    THEME_VARIABLE_DEFAULTS,
    discover_themes,
    theme_from_file,
)
from shunya.tui.widgets import (
    ApprovalBar,
    ContextRing,
    OptionPicker,
    PickerOption,
    PromptInput,
    ShunyaLogo,
    SlashMenu,
    ThinkingBlock,
    ToolCallCard,
    UsagePanel,
)
from shunya.tui.widgets.logo import LOGO_MODES, SPINNER_FRAMES

_LOGO_MODE_IDS = tuple(mode_id for mode_id, _, _ in LOGO_MODES)

FLUSH_INTERVAL = 0.05


@dataclass
class _TurnWidgets:
    """Widgets belonging to a single in-flight assistant turn."""

    user_message: Horizontal
    container: Vertical
    stream: Vertical
    body: ShunyaMarkdown | None
    meta: Static
    has_tool_cards: bool = False
    active_cards: dict[str, deque[ToolCallCard]] = field(default_factory=dict)


@dataclass
class _Turn:
    """Mutable state for a single in-flight assistant turn."""

    widgets: _TurnWidgets
    prompt: str
    start: float
    phase: str = "thinking"
    step_text: str = ""
    total_text: str = ""
    buffer: list[str] = field(default_factory=list)
    reasoning_text: str = ""
    reasoning_buffer: list[str] = field(default_factory=list)
    reasoning_block: ThinkingBlock | None = None


class ShunyaApp(App[None]):
    """Full-screen minimal chat TUI backed by an AgentSession."""

    TITLE = "shunya"

    CSS_PATH = "app.tcss"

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
        logo: str = DEFAULT_LOGO,
        context_window: int = DEFAULT_CONTEXT_WINDOW,
        resume_tool_meta: dict[str, deque[ToolReplayMeta]] | None = None,
        resume_reasoning: dict[int, str] | None = None,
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
        self._requested_logo = logo if logo in _LOGO_MODE_IDS else DEFAULT_LOGO
        self._shunya_themes: list[str] = [DEFAULT_THEME.name]
        catalog = load_model_catalog()
        self._models: dict[str, ModelInfo] = {m.id: m for m in catalog.models}
        self._models_fetched_at = catalog.fetched_at
        self._models_etag = catalog.etag
        self._known_models: list[str] = list(
            dict.fromkeys([session.model, *self._models.keys(), DEFAULT_MODEL])
        )
        self._context_window = context_window
        self._resume_tool_meta = resume_tool_meta or {}
        self._resume_reasoning = resume_reasoning or {}
        self._picker_mode: (
            Literal[
                "settings",
                "settings:permissions",
                "settings:theme",
                "settings:logo",
                "resume",
                "model",
                "thinking",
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
        return Content.assemble((short_cwd(self.session.cwd), "$text-muted"))

    def _sync_theme_accent_class(self) -> None:
        theme = self.current_theme
        has_custom_border = (
            theme.name == DEFAULT_THEME.name
            or "shunya-prompt-border-active" in theme.variables
        )
        self.screen.set_class(not has_custom_border, "theme-native-accent")

    def _model_display_name(self, model_id: str) -> str:
        info = self._models.get(model_id)
        if info is not None and info.display_name:
            return info.display_name
        return model_id

    def _effective_reasoning_label(self) -> str | None:
        info = self._models.get(self.session.model)
        if info is not None and not info.supports_reasoning:
            return None
        if self.session.reasoning_effort is not None:
            return self.session.reasoning_effort
        if info is not None:
            if info.default_reasoning_effort:
                return info.default_reasoning_effort
            if info.supports_reasoning:
                return "on"
        return None

    def _render_chrome(self) -> None:
        self._sync_theme_accent_class()
        self.query_one("#footer-workspace", Static).update(
            self._header_workspace_label()
        )
        mode = self.session.permissions.mode
        footer_parts: list[tuple[str, str]] = [
            (self._model_display_name(self.session.model), "$text-muted")
        ]
        thinking_label = self._effective_reasoning_label()
        if thinking_label is not None:
            footer_parts.extend([("  ·  ", "$text-muted"), (thinking_label, "$text-muted")])
        if self.session.tools_enabled:
            mode_style = "$warning" if mode == "auto" else "$text-muted"
            footer_parts.extend([("  ·  ", "$text-muted"), (mode, mode_style)])
        self.query_one("#footer-model", Static).update(Content.assemble(*footer_parts))
        self._update_context_usage()

    def compose(self) -> ComposeResult:
        with Vertical(id="shell"):
            with Vertical(id="chat-panel"):
                yield ShunyaLogo(mode=self._requested_logo, id="empty-state")
                yield VerticalScroll(id="transcript", classes="hidden")
            yield ApprovalBar(id="approval-bar", classes="hidden")
            yield UsagePanel(id="usage-panel", classes="hidden")
            yield OptionPicker(id="option-picker", classes="hidden")
            yield SlashMenu(id="slash-menu", classes="hidden")
            with Horizontal(id="input-panel"):
                yield Static("›", id="prompt-glyph")
                yield PromptInput(id="prompt", key_filter=self._handle_prompt_key)
            with Horizontal(id="footer-bar"):
                yield Static(id="footer-workspace")
                yield ContextRing(id="footer-context")
                yield Static("", id="footer-spacer")
                yield Static("", id="footer-model")

    async def on_mount(self) -> None:
        self.register_theme(DEFAULT_THEME)
        self._shunya_themes = [DEFAULT_THEME.name]
        for theme in discover_themes().values():
            self.register_theme(theme)
            if theme.name not in self._shunya_themes:
                self._shunya_themes.append(theme.name)

        requested = self._requested_theme
        if requested.endswith(".toml") or os.sep in requested:
            theme = theme_from_file(Path(requested).expanduser())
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
        self.query_one("#prompt", PromptInput).focus()
        self.set_interval(FLUSH_INTERVAL, self._flush_stream)
        self.set_interval(0.1, self._tick)
        if not self.is_headless and is_cache_stale(self._models_fetched_at):
            self._refresh_models_worker(silent=True)

    def _show_transcript(self) -> None:
        self.query_one("#empty-state", ShunyaLogo).hide()
        self.query_one("#transcript", VerticalScroll).remove_class("hidden")

    async def _replay_history(self) -> None:
        """Mount resumed conversation messages and collapsed tool cards."""
        if len(self.session.messages) <= 1:
            return
        self._show_transcript()
        transcript = self.query_one("#transcript", VerticalScroll)
        active_stream: Vertical | None = None
        pending_commands: dict[str, deque[str]] = {}
        meta_queues: dict[str, deque[ToolReplayMeta]] = {
            cid: deque(items) for cid, items in self._resume_tool_meta.items()
        }

        for msg_idx, msg in enumerate(self.session.messages):
            role = msg.get("role")
            if role == "system":
                continue
            if role == "user":
                active_stream = None
                summary = extract_compaction_summary(msg)
                if summary is not None:
                    await self._post_notice("compacted context")
                    continue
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
                        Vertical(active_stream, classes="assistant-message")
                    )
                reasoning = self._resume_reasoning.get(msg_idx)
                if reasoning:
                    await active_stream.mount(ThinkingBlock(reasoning))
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
                        Vertical(active_stream, classes="assistant-message")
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
                card = ToolCallCard(cmd)
                await active_stream.mount(card)
                card.finish(result)

        self._resume_tool_meta = {}
        self._resume_reasoning = {}
        self._update_context_usage()
        self._scroll_to_bottom(force=True)

    def watch_theme(self, theme_name: str) -> None:
        if self.is_mounted:
            self.call_after_refresh(self._render_chrome)

    def on_resize(self, event: events.Resize) -> None:
        self.screen.set_class(event.size.width < 84, "narrow")
        if self.is_mounted:
            self._render_chrome()

    def on_click(self, event: events.Click) -> None:
        if self.screen.get_selected_text():
            return
        prompt = self.query_one("#prompt", PromptInput)
        if not prompt.disabled and self.focused is not prompt:
            prompt.focus()

    async def _handle_prompt_key(self, event: events.Key) -> bool:
        """Intercept overlay navigation and prompt history keys inside PromptInput."""
        usage_panel = self.query_one("#usage-panel", UsagePanel)
        if usage_panel.is_open and event.key in ("escape", "enter"):
            usage_panel.hide()
            event.stop()
            event.prevent_default()
            return True

        picker = self.query_one("#option-picker", OptionPicker)
        if picker.is_open:
            key = event.key
            if key == "up":
                picker.move(-1)
                event.stop()
                event.prevent_default()
                return True
            if key == "down":
                picker.move(1)
                event.stop()
                event.prevent_default()
                return True
            if key == "enter":
                opt = picker.selected()
                event.stop()
                event.prevent_default()
                if opt is not None:
                    await self._handle_picker_select(opt.id)
                return True
            if key == "escape":
                event.stop()
                event.prevent_default()
                await self._handle_picker_cancel()
                return True
            return False

        menu = self.query_one("#slash-menu", SlashMenu)
        if menu.is_open:
            key = event.key
            if key == "up":
                menu.move(-1)
                event.stop()
                event.prevent_default()
                return True
            if key == "down":
                menu.move(1)
                event.stop()
                event.prevent_default()
                return True
            if key == "tab":
                spec = menu.selected()
                if spec is not None:
                    prompt_input = self.query_one("#prompt", PromptInput)
                    prompt_input.value = f"/{spec.name}" + (
                        " " if spec.takes_args else ""
                    )
                    prompt_input.cursor_to_end()
                    if spec.takes_args:
                        menu.hide()
                event.stop()
                event.prevent_default()
                return True
            if key == "enter":
                spec = menu.selected()
                if spec is not None:
                    prompt_input = self.query_one("#prompt", PromptInput)
                    self._record_history(prompt_input.value.strip())
                    prompt_input.value = ""
                    menu.hide()
                    event.stop()
                    event.prevent_default()
                    await self._execute_slash_command(spec.name, [])
                return True
            if key == "escape":
                menu.hide()
                event.stop()
                event.prevent_default()
                return True
            return False

        if self._busy or not self._history:
            return False
        prompt_input = self.query_one("#prompt", PromptInput)
        if event.key == "up" and prompt_input.on_first_line:
            if self._history_index is None:
                self._history_draft = prompt_input.value
                self._history_index = len(self._history) - 1
            elif self._history_index > 0:
                self._history_index -= 1
            else:
                return False
            prompt_input.value = self._history[self._history_index]
            prompt_input.cursor_to_end()
            event.stop()
            event.prevent_default()
            return True
        if event.key == "down" and prompt_input.on_last_line:
            if self._history_index is None:
                return False
            if self._history_index < len(self._history) - 1:
                self._history_index += 1
                prompt_input.value = self._history[self._history_index]
            else:
                self._history_index = None
                prompt_input.value = self._history_draft
            prompt_input.cursor_to_end()
            event.stop()
            event.prevent_default()
            return True
        return False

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

        if await self._handle_prompt_key(event):
            return

    def _record_history(self, prompt: str) -> None:
        if prompt and (not self._history or self._history[-1] != prompt):
            self._history.append(prompt)
        self._history_index = None
        self._history_draft = ""

    async def on_text_area_changed(self, event: TextArea.Changed) -> None:
        if event.text_area.id != "prompt":
            return
        menu = self.query_one("#slash-menu", SlashMenu)
        val = event.text_area.text
        if val:
            self.query_one("#usage-panel", UsagePanel).hide()
        if (
            self._busy
            or self._picker_mode is not None
            or not val.startswith("/")
            or " " in val
            or "\n" in val
        ):
            menu.hide()
            return
        await menu.set_items(match_commands(val[1:]))

    async def on_slash_menu_picked(self, event: SlashMenu.Picked) -> None:
        prompt_input = self.query_one("#prompt", PromptInput)
        self._record_history(f"/{event.spec.name}")
        prompt_input.value = ""
        self.query_one("#slash-menu", SlashMenu).hide()
        prompt_input.focus()
        await self._execute_slash_command(event.spec.name, [])

    async def on_option_picker_selected(self, event: OptionPicker.Selected) -> None:
        await self._handle_picker_select(event.option_id)

    def on_usage_panel_closed(self, event: UsagePanel.Closed) -> None:
        self.query_one("#usage-panel", UsagePanel).hide()
        self.query_one("#prompt", PromptInput).focus()

    async def _post_notice(self, text: str) -> None:
        self._show_transcript()
        transcript = self.query_one("#transcript", VerticalScroll)
        if "\n" in text:
            await transcript.mount(
                Static(text, markup=False, classes="system-notice-multiline")
            )
        else:
            await transcript.mount(
                Horizontal(
                    Rule(classes="notice-rule"),
                    Static(text, markup=False, classes="notice-text"),
                    Rule(classes="notice-rule"),
                    classes="system-notice",
                )
            )
        self._scroll_to_bottom(force=True)

    def _close_picker(self) -> None:
        self._picker_mode = None
        self.query_one("#option-picker", OptionPicker).hide()
        prompt_input = self.query_one("#prompt", PromptInput)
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
            PickerOption(
                id="logo",
                label="logo",
                meta=self.query_one("#empty-state", ShunyaLogo).mode,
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

    async def _open_logo_picker(self) -> None:
        self._picker_mode = "settings:logo"
        current = self.query_one("#empty-state", ShunyaLogo).mode
        options = [
            PickerOption(
                id=mode_id,
                label=mode_id,
                meta=desc,
                active=(mode_id == current),
            )
            for mode_id, desc, _ in LOGO_MODES
        ]
        await self.query_one("#option-picker", OptionPicker).show_options(
            "settings · logo",
            options,
            hint="↑/↓ move · enter select · esc back",
        )

    def _sync_known_models(self) -> None:
        self._known_models = list(
            dict.fromkeys([self.session.model, *self._models.keys(), DEFAULT_MODEL])
        )

    def _set_active_model(self, model_id: str) -> None:
        switched = model_id != self.session.model
        self.session.model = model_id
        info = self._models.get(model_id)
        if info is not None and info.context_length:
            self._context_window = info.context_length
            self.session.context_window = info.context_length
        if switched:
            self.session.reasoning_effort = None
            try:
                delete_config_key("reasoning_effort")
            except ConfigError as exc:
                self.call_later(self._post_notice, f"Could not clear thinking setting: {exc}")
        self._sync_known_models()
        self._render_chrome()

    def _allowed_thinking_choices(self) -> tuple[str, ...]:
        info = self._models.get(self.session.model)
        if info is None:
            return DEFAULT_REASONING_EFFORT_CHOICES
        if not info.supports_reasoning:
            return ()
        return info.reasoning_efforts

    async def _apply_thinking(self, raw_level: str) -> None:
        level = raw_level.strip().lower()
        info = self._models.get(self.session.model)
        if level == "default":
            self.session.reasoning_effort = None
            try:
                delete_config_key("reasoning_effort")
            except ConfigError as exc:
                await self._post_notice(f"Could not save thinking setting: {exc}")
            self._render_chrome()
            return

        allowed = self._allowed_thinking_choices()
        if not allowed:
            await self._post_notice(
                f"{self._model_display_name(self.session.model)} does not support configurable thinking."
            )
            return
        if level not in allowed:
            valid = ", ".join(("default", *allowed))
            await self._post_notice(
                f"Unsupported thinking level: {level} (available: {valid})"
            )
            return
        self.session.reasoning_effort = level
        try:
            save_config_value("reasoning_effort", level)
        except ConfigError as exc:
            await self._post_notice(f"Could not save thinking setting: {exc}")
        self._render_chrome()

    async def _open_thinking_picker(self) -> None:
        info = self._models.get(self.session.model)
        if info is not None and not info.supports_reasoning:
            await self._post_notice(
                f"{self._model_display_name(self.session.model)} does not support configurable thinking."
            )
            return
        allowed = self._allowed_thinking_choices()
        default_meta = (
            f"model default ({info.default_reasoning_effort})"
            if info is not None and info.default_reasoning_effort
            else ("thinking on (model default)" if info is not None and info.supports_reasoning else "model default")
        )
        current = self.session.reasoning_effort
        options = [
            PickerOption(
                id="default",
                label="default",
                meta=default_meta,
                active=(current is None),
            )
        ]
        for effort in allowed:
            meta = "disable thinking" if effort == "none" else ""
            options.append(
                PickerOption(
                    id=effort,
                    label=effort,
                    meta=meta,
                    active=(current == effort),
                )
            )
        self._picker_mode = "thinking"
        await self.query_one("#option-picker", OptionPicker).show_options(
            f"thinking · {self._model_display_name(self.session.model)}",
            options,
            hint="↑/↓ move · enter select · esc close",
        )

    @work(exclusive=True, group="models")
    async def _refresh_models_worker(self, *, silent: bool = True) -> None:
        await self._refresh_models(silent=silent)

    async def _refresh_models(self, *, silent: bool = False) -> None:
        try:
            fetched, new_etag = await self.session.client.list_models(
                etag=self._models_etag
            )
        except APIError as exc:
            if not silent:
                await self._post_notice(f"Failed to refresh models: {exc}")
            return

        if fetched is None:
            # 304 Not Modified: keep cached list and bump fetched_at timestamp.
            try:
                self._models_fetched_at = save_model_cache(
                    list(self._models.values()), etag=new_etag or self._models_etag
                )
            except OSError:
                pass
            if not silent:
                await self._post_notice(f"models up to date ({len(self._models)})")
            return

        if not fetched:
            if not silent:
                await self._post_notice("Model list endpoint returned no chat models.")
            return
        try:
            save_model_cache(fetched, etag=new_etag)
        except OSError as exc:
            if not silent:
                await self._post_notice(f"Could not save model cache: {exc}")
        # Reload through load_model_catalog so ~/.shunya/models.json overrides apply.
        catalog = load_model_catalog()
        self._models = {m.id: m for m in catalog.models}
        self._models_fetched_at = catalog.fetched_at
        self._models_etag = catalog.etag
        self._sync_known_models()
        active_info = self._models.get(self.session.model)
        if active_info is not None and active_info.context_length:
            self._context_window = active_info.context_length
            self.session.context_window = active_info.context_length
        self._render_chrome()
        if not silent:
            await self._post_notice(f"refreshed {len(self._models)} models")

    def _format_model_meta(self, model_id: str) -> str:
        info = self._models.get(model_id)
        if info is None:
            return ""
        parts: list[str] = []
        if info.context_length:
            parts.append(f"{fmt_tokens(info.context_length)} ctx")
        if info.access != "standard":
            parts.append(info.access)
        if info.status and info.status != "ga":
            parts.append(info.status)
        return " · ".join(parts)

    async def _open_model_picker(self) -> None:
        self._sync_known_models()
        self._picker_mode = "model"
        options = [
            PickerOption(
                id=name,
                label=name,
                meta=self._format_model_meta(name),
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
        if self._picker_mode in ("settings:permissions", "settings:theme", "settings:logo"):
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
            elif option_id == "logo":
                await self._open_logo_picker()
            return

        if mode == "settings:permissions":
            parsed = parse_permission_mode(option_id)
            if parsed is not None:
                self.session.permissions.mode = parsed
                self._render_chrome()
                self._close_picker()
            return

        if mode == "settings:theme":
            if option_id in self._shunya_themes:
                self.theme = option_id
                self._close_picker()
            return

        if mode == "settings:logo":
            if option_id in _LOGO_MODE_IDS:
                self._close_picker()
                await self._apply_logo_mode(option_id)
            return

        if mode == "model":
            self._set_active_model(option_id)
            self._close_picker()
            return

        if mode == "thinking":
            self._close_picker()
            await self._apply_thinking(option_id)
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

        resumed_model = loaded.model or self.session.model
        info = self._models.get(resumed_model)
        if info is not None and info.context_length:
            self._context_window = info.context_length

        active_store = self.session.store
        self.session = AgentSession.from_loaded(
            loaded,
            client=self.session.client,
            model=resumed_model,
            cwd=self.session.cwd,
            tools_enabled=self.session.tools_enabled,
            permissions=self.session.permissions,
            max_turns=self.session.max_turns,
            store=active_store,
            context_window=self._context_window,
            reasoning_effort=resolve_reasoning_effort(info, self.session.reasoning_effort),
        )
        self._history = []
        self._history_index = None
        self._history_draft = ""
        self._resume_tool_meta = loaded.tool_meta
        self._resume_reasoning = loaded.reasoning_by_index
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
        if name == "compact":
            instructions = " ".join(args).strip() or None
            self._worker = self._run_compact(instructions)
            return
        if name == "model":
            if not args:
                await self._open_model_picker()
                if not self.is_headless and is_cache_stale(self._models_fetched_at):
                    self._refresh_models_worker(silent=True)
                return
            new_model = " ".join(args).strip()
            if not new_model:
                await self._post_notice("Usage: /model <name|refresh>")
                return
            if new_model.lower() == "refresh":
                await self._refresh_models(silent=False)
                return
            self._set_active_model(new_model)
            return
        if name == "thinking":
            if not args:
                await self._open_thinking_picker()
                return
            await self._apply_thinking(args[0])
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
                self._render_chrome()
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
            if key == "logo":
                if len(args) < 2:
                    await self._open_logo_picker()
                    return
                target = args[1].lower()
                if target not in _LOGO_MODE_IDS:
                    valid = ", ".join(_LOGO_MODE_IDS)
                    await self._post_notice(f"Unknown logo mode: {target} (available: {valid})")
                    return
                await self._apply_logo_mode(target)
                return
            await self._post_notice(
                f"Unknown setting: {key} (available: permissions, theme, logo)"
            )
            return
        await self._post_notice(f"Unknown command: /{name}")

    async def _apply_logo_mode(self, mode_id: str) -> None:
        self.query_one("#empty-state", ShunyaLogo).set_mode(mode_id)
        try:
            save_config_value("logo", mode_id)
        except ConfigError as exc:
            await self._post_notice(f"Could not save logo setting: {exc}")

    async def on_prompt_input_submitted(self, event: PromptInput.Submitted) -> None:
        prompt = event.value.strip()
        if self._busy:
            return
        if not prompt:
            event.prompt.value = ""
            return

        parsed = parse_slash_command(prompt)
        if parsed is not None:
            self._record_history(prompt)
            event.prompt.value = ""
            self.query_one("#slash-menu", SlashMenu).hide()
            await self._execute_slash_command(parsed[0], parsed[1])
            return

        self._record_history(prompt)
        self.query_one("#slash-menu", SlashMenu).hide()

        event.prompt.value = ""
        event.prompt.disabled = True
        self.query_one("#input-panel", Horizontal).add_class("busy")
        self._show_transcript()

        transcript = self.query_one("#transcript", VerticalScroll)
        user_message = Horizontal(
            Static(prompt, markup=False, classes="user-text"),
            classes="user-message",
        )
        await transcript.mount(user_message)

        body = ShunyaMarkdown("", classes="assistant-body hidden")
        stream = Vertical(body, classes="assistant-stream")
        meta = Static("", classes="assistant-meta hidden")
        container = Vertical(stream, meta, classes="assistant-message")
        await transcript.mount(container)

        self._turn = _Turn(
            widgets=_TurnWidgets(
                user_message=user_message,
                container=container,
                stream=stream,
                body=body,
                meta=meta,
            ),
            prompt=prompt,
            start=time.monotonic(),
        )
        self._set_input_status(
            Content.assemble((f"{SPINNER_FRAMES[0]} ", "$primary"), ("thinking", "$text-muted")),
            Content.assemble(("esc stop", "$text-muted")),
        )
        self._scroll_to_bottom(force=True)
        self._update_context_usage()

        self._worker = self._run_turn(prompt)

    @work(exclusive=True, group="chat")
    async def _run_compact(self, instructions: str | None) -> None:
        self.query_one("#input-panel", Horizontal).add_class("busy")
        prompt_input = self.query_one("#prompt", PromptInput)
        prompt_input.disabled = True
        self._set_input_status(
            Content.assemble((f"{SPINNER_FRAMES[0]} ", "$primary"), ("compacting", "$text-muted"))
        )
        try:
            result = await self.session.compact(instructions)
        except Exception as exc:  # noqa: BLE001 - surface error cleanly in TUI
            await self._post_notice(f"Compaction failed: {exc}")
        else:
            if result is None:
                await self._post_notice("Nothing to compact yet.")
            else:
                await self._post_notice(
                    f"compacted {result.summarized_count} msgs · "
                    f"{fmt_tokens(result.tokens_before)} → {fmt_tokens(result.tokens_after)}"
                )
        finally:
            self._worker = None
            self._set_input_status(None, None)
            self.query_one("#input-panel", Horizontal).remove_class("busy")
            prompt_input.disabled = False
            prompt_input.focus()
            self._update_context_usage()

    @work(exclusive=True, group="chat")
    async def _run_turn(self, prompt: str) -> None:
        try:
            await self.session.ask(
                prompt,
                on_delta=self._on_delta,
                on_reasoning=self._on_reasoning,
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

    def _on_reasoning(self, chunk: str) -> None:
        turn = self._turn
        if turn is None:
            return
        turn.phase = "thinking"
        turn.reasoning_buffer.append(chunk)

    def _on_delta(self, chunk: str) -> None:
        # Runs on the event loop; the interval timer flushes the buffer.
        turn = self._turn
        if turn is None:
            return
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
                    elif isinstance(event, CompactionStarted):
                        if self._turn is not None:
                            self._turn.phase = "compacting"
                    elif isinstance(event, CompactionFinished):
                        if self._turn is not None:
                            self._turn.phase = "thinking"
                        r = event.result
                        await self._post_notice(
                            f"compacted {r.summarized_count} msgs · "
                            f"{fmt_tokens(r.tokens_before)} → {fmt_tokens(r.tokens_after)}"
                        )
                        self._update_context_usage()
                    elif isinstance(event, CompactionFailed):
                        if self._turn is not None:
                            self._turn.phase = "thinking"
                        await self._post_notice(
                            f"auto-compaction failed: {event.error}"
                        )
                    elif isinstance(event, RequestRetrying):
                        if self._turn is not None:
                            self._turn.phase = (
                                f"retrying {event.attempt}/{event.max_retries} · "
                                f"{event.reason} · {event.delay_s:.1f}s"
                            )
            finally:
                self._draining_events = False

    async def _handle_tool_started(self, event: ToolCallStarted) -> None:
        turn = self._turn
        if turn is None:
            return
        await self._flush_stream()
        turn.reasoning_block = None
        turn.reasoning_text = ""
        turn.widgets.body = None
        turn.step_text = ""
        turn.phase = "running"
        card = ToolCallCard(event.command)
        turn.widgets.has_tool_cards = True
        turn.widgets.active_cards.setdefault(event.call_id, deque()).append(card)
        await turn.widgets.stream.mount(card)
        self._scroll_to_bottom()

    async def _handle_tool_finished(self, event: ToolCallFinished) -> None:
        turn = self._turn
        if turn is None:
            return
        await self._flush_stream()
        pending = turn.widgets.active_cards.get(event.call_id)
        if pending:
            card = pending.popleft()
            if not pending:
                del turn.widgets.active_cards[event.call_id]
        else:
            turn.widgets.body = None
            turn.step_text = ""
            card = ToolCallCard(event.command)
            turn.widgets.has_tool_cards = True
            await turn.widgets.stream.mount(card)
        card.finish(event.result)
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
            turn.phase = "approve?"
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
            if turn is not None and turn.phase == "approve?":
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
            if turn is None or (not turn.buffer and not turn.reasoning_buffer):
                return
            if turn.reasoning_buffer:
                rchunk = "".join(turn.reasoning_buffer)
                turn.reasoning_buffer.clear()
                turn.reasoning_text += rchunk
                block = turn.reasoning_block
                if block is None:
                    block = ThinkingBlock(turn.reasoning_text)
                    turn.reasoning_block = block
                    if turn.widgets.body is not None and not turn.step_text:
                        await turn.widgets.stream.mount(block, before=turn.widgets.body)
                    else:
                        await turn.widgets.stream.mount(block)
                else:
                    block.set_text(turn.reasoning_text)
            if turn.buffer:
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
            self._scroll_to_bottom()
        finally:
            self._reset_turn_state()
            self._update_context_usage()

    async def _cancel_turn(self) -> None:
        try:
            await self._drain_events()
            turn = self._turn
            if turn is None or not self.is_running or not self.is_mounted:
                return
            await self._flush_stream()
            if (
                not turn.total_text
                and not turn.widgets.has_tool_cards
                and not turn.reasoning_text
            ):
                await turn.widgets.container.remove()
            else:
                turn.widgets.meta.update(Content.assemble(("cancelled", "$text-muted")))
                turn.widgets.meta.remove_class("hidden")
            self._scroll_to_bottom()
        finally:
            self._reset_turn_state()
            self._update_context_usage()

    async def _fail_turn(self, error: str) -> None:
        restore_prompt: str | None = None
        try:
            await self._drain_events()
            turn = self._turn
            if turn is None:
                return
            await self._flush_stream()
            restore_prompt = turn.prompt
            if not turn.widgets.has_tool_cards:
                await turn.widgets.container.remove()
                await turn.widgets.user_message.remove()
            else:
                turn.widgets.meta.update(Content.assemble(("failed", "$error")))
                turn.widgets.meta.remove_class("hidden")
            note = (
                "rolled back from context — press Enter to retry"
                if turn.widgets.has_tool_cards
                else "not sent — press Enter to retry"
            )
            await self.query_one("#transcript", VerticalScroll).mount(
                Horizontal(
                    Static("×", classes="error-glyph"),
                    Static(
                        f"{error}\n({note})",
                        markup=False,
                        classes="error-text",
                    ),
                    classes="error-message",
                )
            )
            self._scroll_to_bottom()
        finally:
            self._reset_turn_state(restore_prompt=restore_prompt)
            self._update_context_usage()

    def _reset_turn_state(self, *, restore_prompt: str | None = None) -> None:
        self._turn = None
        self._worker = None
        self._event_queue.clear()
        self._draining_events = False
        if self._approval_future is not None and not self._approval_future.done():
            self._approval_future.cancel()
        self._approval_future = None
        if not self.is_running or not self.is_mounted:
            return
        self.query_one("#approval-bar", ApprovalBar).hide()
        self._set_input_status(None, None)
        self.query_one("#input-panel", Horizontal).remove_class("busy")
        prompt_input = self.query_one("#prompt", PromptInput)
        prompt_input.disabled = False
        if restore_prompt and not prompt_input.value.strip():
            prompt_input.value = restore_prompt
            prompt_input.cursor_to_end()
        prompt_input.focus()

    def _set_input_status(
        self,
        title: Content | str | None,
        subtitle: Content | str | None = None,
    ) -> None:
        input_panel = self.query_one("#input-panel", Horizontal)
        input_panel.border_title = title
        input_panel.border_subtitle = subtitle

    def _tick(self) -> None:
        turn = self._turn
        if turn is None:
            return
        self._spinner_index += 1
        frame = SPINNER_FRAMES[(self._spinner_index // 3) % len(SPINNER_FRAMES)]
        elapsed = time.monotonic() - turn.start
        turn_est_tokens = len(turn.total_text) // 4
        step_est_tokens = (len(turn.step_text) + len(turn.reasoning_text)) // 4
        phase = turn.phase

        right_parts: list[tuple[str, str]] = [(fmt_elapsed(elapsed), "$text-muted")]
        if turn_est_tokens > 0:
            right_parts.extend([(" · ", "$text-muted"), (f"{fmt_tokens(turn_est_tokens)} tok", "$text-muted")])
        right_parts.extend([(" · ", "$text-muted"), ("esc stop", "$text-muted")])
        phase_style = "$warning" if turn.phase.startswith("retrying") else "$text-muted"
        self._set_input_status(
            Content.assemble((f"{frame} ", "$primary"), (phase, phase_style)),
            Content.assemble(*right_parts),
        )

        self._update_context_usage(extra=step_est_tokens)

    def on_context_ring_clicked(self, event: ContextRing.Clicked) -> None:
        panel = self.query_one("#usage-panel", UsagePanel)
        if panel.is_open:
            panel.hide()
            self.query_one("#prompt", PromptInput).focus()
        else:
            self.query_one("#slash-menu", SlashMenu).hide()
            self._close_picker()
            panel.show_usage(self.session, self._context_window)

    def _update_context_usage(self, extra: int = 0) -> None:
        if not self.is_running or not self.is_mounted:
            return
        last = self.session.last_usage
        used = last.prompt_tokens + last.completion_tokens + extra
        self.query_one("#footer-context", ContextRing).set_usage(
            used=used, window=self._context_window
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
        transcript = self.query_one("#transcript", VerticalScroll)
        transcript.remove_children()
        transcript.add_class("hidden")
        self.query_one("#empty-state", ShunyaLogo).show()
        self.session.reset()
        self._reset_turn_state()
        self._update_context_usage()


async def run_tui(
    session: AgentSession,
    *,
    theme: str = DEFAULT_THEME_NAME,
    logo: str = DEFAULT_LOGO,
    context_window: int = DEFAULT_CONTEXT_WINDOW,
    resume_tool_meta: dict[str, deque[ToolReplayMeta]] | None = None,
    resume_reasoning: dict[int, str] | None = None,
) -> int:
    """Launch the Textual TUI for the given session."""
    await ShunyaApp(
        session,
        theme=theme,
        logo=logo,
        context_window=context_window,
        resume_tool_meta=resume_tool_meta,
        resume_reasoning=resume_reasoning,
    ).run_async()
    return 0
