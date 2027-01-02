"""Textual TUI for shunya."""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from collections import deque
from contextlib import suppress
from pathlib import Path
from typing import Literal

from textual import events
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.content import Content
from textual.widgets import Rule, Static, TextArea
from textual.worker import Worker

from shunya import __version__
from shunya.config import (
    DEFAULT_CONTEXT_WINDOW,
    DEFAULT_LOGO,
    DEFAULT_MODEL,
    DEFAULT_THEME as DEFAULT_THEME_NAME,
)
from shunya.core.agent import AgentEvent, AgentSession
from shunya.core.compaction import extract_compaction_summary
from shunya.core.commands import match_commands, parse_slash_command
from shunya.core.mentions import (
    ActiveMention,
    MentionIndex,
    MentionItem,
    expand_mentions,
    find_active_mention,
)
from shunya.core.models import ModelInfo, is_cache_stale, load_model_catalog
from shunya.core.permissions import ApprovalDecision
from shunya.core.sessions import ToolReplayMeta
from shunya.core.tools import ToolResult
from shunya.tui.commands import CommandsMixin
from shunya.tui.format import short_cwd
from shunya.tui.markdown import ShunyaMarkdown
from shunya.tui.themes import (
    DEFAULT_THEME,
    THEME_VARIABLE_DEFAULTS,
    discover_themes,
    theme_from_file,
)
from shunya.tui.turns import FLUSH_INTERVAL, TurnsMixin, _Turn, _TurnWidgets
from shunya.tui.widgets import (
    ApprovalBar,
    ContextRing,
    MentionMenu,
    OptionPicker,
    PromptInput,
    ShunyaLogo,
    SlashMenu,
    ThinkingBlock,
    ToolCallCard,
    UsagePanel,
)
from shunya.tui.widgets.logo import LOGO_MODES, SPINNER_FRAMES

_LOGO_MODE_IDS = tuple(mode_id for mode_id, _, _ in LOGO_MODES)


class ShunyaApp(CommandsMixin, TurnsMixin, App[None]):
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
        self._compacting = False
        self._compact_start = 0.0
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
        self._mention_index = MentionIndex(session.cwd)
        self._active_mention: ActiveMention | None = None

    @property
    def _busy(self) -> bool:
        return self._turn is not None or self._compacting

    def get_theme_variable_defaults(self) -> dict[str, str]:
        return dict(THEME_VARIABLE_DEFAULTS)

    def _header_workspace_label(self) -> Content:
        return Content.assemble(
            (short_cwd(self.session.cwd), "$text-muted"),
            (f"  ·  v{__version__}", "$text-muted"),
        )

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
            yield MentionMenu(id="mention-menu", classes="hidden")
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
                display_text, attached_labels = _split_attached_context(text)
                if display_text and (not self._history or self._history[-1] != display_text):
                    self._history.append(display_text)
                await transcript.mount(
                    Horizontal(
                        Static(display_text, markup=False, classes="user-text"),
                        classes="user-message",
                    )
                )
                if attached_labels:
                    await transcript.mount(
                        Static(
                            f"attached: {', '.join(attached_labels)}",
                            markup=False,
                            classes="user-attachments",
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

        mention_menu = self.query_one("#mention-menu", MentionMenu)
        if mention_menu.is_open:
            key = event.key
            if key == "up":
                mention_menu.move(-1)
                event.stop()
                event.prevent_default()
                return True
            if key == "down":
                mention_menu.move(1)
                event.stop()
                event.prevent_default()
                return True
            if key in ("tab", "enter"):
                item = mention_menu.selected()
                if item is not None:
                    self._apply_mention_choice(item)
                event.stop()
                event.prevent_default()
                return True
            if key == "escape":
                self._hide_mention_menu()
                event.stop()
                event.prevent_default()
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

    def _hide_mention_menu(self) -> None:
        self._active_mention = None
        self.query_one("#mention-menu", MentionMenu).hide()

    def _apply_mention_choice(self, item: MentionItem) -> None:
        mention = self._active_mention
        self._hide_mention_menu()
        if mention is None:
            return
        prompt_input = self.query_one("#prompt", PromptInput)
        # Trailing space after files; none after directories so step-through keeps going.
        suffix = "" if item.insert.endswith("/") else " "
        prompt_input.replace_range(
            (mention.row, mention.start_col),
            (mention.row, mention.end_col),
            f"@{item.insert}{suffix}",
        )
        prompt_input.focus()

    async def on_mention_menu_picked(self, event: MentionMenu.Picked) -> None:
        self._apply_mention_choice(event.item)

    async def on_text_area_changed(self, event: TextArea.Changed) -> None:
        if event.text_area.id != "prompt":
            return
        menu = self.query_one("#slash-menu", SlashMenu)
        val = event.text_area.text
        if val:
            self.query_one("#usage-panel", UsagePanel).hide()
        if self._busy or self._picker_mode is not None:
            menu.hide()
            self._hide_mention_menu()
            return
        if val.startswith("/") and " " not in val and "\n" not in val:
            self._hide_mention_menu()
            await menu.set_items(match_commands(val[1:]))
            return
        menu.hide()
        row, col = event.text_area.cursor_location
        lines = event.text_area.document.lines
        line_text = lines[row] if 0 <= row < len(lines) else ""
        active = find_active_mention(line_text, row, col)
        if active is None:
            self._hide_mention_menu()
            return
        self._active_mention = active
        items = self._mention_index.search(active.query, limit=12)
        await self.query_one("#mention-menu", MentionMenu).set_items(items)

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
            self._hide_mention_menu()
            await self._execute_slash_command(parsed[0], parsed[1])
            return

        self._record_history(prompt)
        self.query_one("#slash-menu", SlashMenu).hide()
        self._hide_mention_menu()

        expanded = expand_mentions(prompt, self.session.cwd)

        event.prompt.value = ""
        event.prompt.disabled = True
        self.query_one("#input-panel", Horizontal).add_class("busy")
        self._show_transcript()

        transcript = self.query_one("#transcript", VerticalScroll)
        user_message = Horizontal(
            Static(expanded.display_prompt, markup=False, classes="user-text"),
            classes="user-message",
        )
        await transcript.mount(user_message)
        attachments_widget: Static | None = None
        if expanded.attachments:
            labels = ", ".join(att.label for att in expanded.attachments)
            attachments_widget = Static(
                f"attached: {labels}",
                markup=False,
                classes="user-attachments",
            )
            await transcript.mount(attachments_widget)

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
                attachments=attachments_widget,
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

        self._worker = self._run_turn(expanded.llm_prompt)

    def _show_usage(self) -> None:
        info = self._models.get(self.session.model)
        self.query_one("#usage-panel", UsagePanel).show_usage(
            self.session,
            self._context_window,
            pricing=info.pricing if info is not None else None,
        )

    def on_context_ring_clicked(self, event: ContextRing.Clicked) -> None:
        panel = self.query_one("#usage-panel", UsagePanel)
        if panel.is_open:
            panel.hide()
            self.query_one("#prompt", PromptInput).focus()
        else:
            self.query_one("#slash-menu", SlashMenu).hide()
            self._hide_mention_menu()
            self._close_picker()
            self._show_usage()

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
        self._hide_mention_menu()
        self.query_one("#usage-panel", UsagePanel).hide()
        self._close_picker()
        transcript = self.query_one("#transcript", VerticalScroll)
        transcript.remove_children()
        transcript.add_class("hidden")
        self.query_one("#empty-state", ShunyaLogo).show()
        self.session.reset()
        self._mention_index.refresh()
        self._reset_turn_state()
        self._update_context_usage()


def _split_attached_context(text: str) -> tuple[str, list[str]]:
    """Strip appended <attached-context> block for clean transcript replay."""
    marker = "\n\n<attached-context>\n"
    if marker not in text or not text.rstrip().endswith("</attached-context>"):
        return text, []
    head, block = text.rsplit(marker, 1)
    labels: list[str] = []
    fence_len = 0
    for line in block.splitlines():
        if line.startswith("`"):
            match = re.match(r"^(`+)", line)
            ticks = len(match.group(1)) if match else 0
            if fence_len == 0 and ticks >= 3:
                fence_len = ticks
                continue
            if fence_len and ticks >= fence_len and not line[ticks:].strip():
                fence_len = 0
                continue
        if fence_len:
            continue
        if line.startswith("### "):
            label = line[4:].strip()
            if " (line" in label:
                label = label.split(" (line", 1)[0]
            if label:
                labels.append(label)
    return head, labels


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
