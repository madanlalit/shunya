"""Slash commands, pickers, model/thinking/logo settings, and session resume."""

from __future__ import annotations

from textual import work
from textual.containers import VerticalScroll

from shunya.config import (
    ConfigError,
    DEFAULT_MODEL,
    save_config_value,
)
from shunya.core.client import APIError
from shunya.core.commands import (
    allowed_thinking_choices,
    apply_thinking_level,
    parse_permission_mode,
    refresh_model_catalog,
    resume_loaded_session,
    switch_model,
)
from shunya.core.models import is_cache_stale
from shunya.core.sessions import SessionError, SessionStore
from shunya.tui.format import fmt_tokens
from shunya.tui.themes import DEFAULT_THEME
from shunya.tui.widgets import (
    OptionPicker,
    PickerOption,
    PromptInput,
    ShunyaLogo,
    UsagePanel,
)
from shunya.tui.widgets.logo import LOGO_MODES

_LOGO_MODE_IDS = tuple(mode_id for mode_id, _, _ in LOGO_MODES)


class CommandsMixin:
    """Picker flows, slash commands, settings persistence, and session resume."""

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
        result = switch_model(self.session, model_id, self._models)
        self._context_window = result.context_window
        if result.warning:
            self.call_later(
                self._post_notice, f"Could not clear thinking setting: {result.warning}"
            )
        self._sync_known_models()
        self._render_chrome()

    def _allowed_thinking_choices(self) -> tuple[str, ...]:
        return allowed_thinking_choices(self.session.model, self._models)

    async def _apply_thinking(self, raw_level: str) -> None:
        update = apply_thinking_level(self.session, raw_level, self._models)
        if update.warning:
            await self._post_notice(f"Could not save thinking setting: {update.warning}")
        if update.status == "unsupported":
            await self._post_notice(
                f"{update.display_name} does not support configurable thinking."
            )
            return
        if update.status == "invalid":
            valid = ", ".join(("default", *update.allowed))
            await self._post_notice(
                f"Unsupported thinking level: {update.level} (available: {valid})"
            )
            return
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
            else (
                "thinking on (model default)"
                if info is not None and info.supports_reasoning
                else "model default"
            )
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
            result = await refresh_model_catalog(
                self.session, etag=self._models_etag
            )
        except APIError as exc:
            if not silent:
                await self._post_notice(f"Failed to refresh models: {exc}")
            return

        if result.status == "unchanged":
            if result.touched_at is not None:
                self._models_fetched_at = result.touched_at
            if not silent:
                await self._post_notice(f"models up to date ({len(self._models)})")
            return

        if result.status == "empty":
            if not silent:
                await self._post_notice("Model list endpoint returned no chat models.")
            return

        if result.warning and not silent:
            await self._post_notice(f"Could not save model cache: {result.warning}")
        if result.catalog is not None:
            self._models = {m.id: m for m in result.catalog.models}
            self._models_fetched_at = result.catalog.fetched_at
            self._models_etag = result.catalog.etag
        self._sync_known_models()
        self._context_window = self.session.context_window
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

        self.session, self._context_window = resume_loaded_session(
            loaded, self.session, self._models
        )
        self._history = []
        self._history_index = None
        self._history_draft = ""
        self._resume_tool_meta = loaded.tool_meta
        self._resume_reasoning = loaded.reasoning_by_index
        self._mention_index.refresh()
        transcript = self.query_one("#transcript", VerticalScroll)
        await transcript.remove_children()
        self._render_chrome()
        if len(self.session.messages) <= 1:
            transcript.add_class("hidden")
            self.query_one("#empty-state", ShunyaLogo).show()
        else:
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
                    await self._post_notice(
                        f"Unknown logo mode: {target} (available: {valid})"
                    )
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
