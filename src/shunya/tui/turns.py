"""Streaming turn lifecycle, event draining, tool cards, and approvals."""

from __future__ import annotations

import asyncio
import time
from collections import deque
from dataclasses import dataclass, field

from textual import work
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.content import Content
from textual.widgets import Static

from shunya.core.agent import (
    AgentEvent,
    CompactionFailed,
    CompactionFinished,
    CompactionStarted,
    MaxTurnsReached,
    RequestRetrying,
    ToolCallFinished,
    ToolCallStarted,
)
from shunya.core.permissions import ApprovalDecision, ApprovalRequest
from shunya.tui.format import fmt_elapsed, fmt_tokens
from shunya.tui.markdown import ShunyaMarkdown
from shunya.tui.widgets import (
    ApprovalBar,
    PromptInput,
    ThinkingBlock,
    ToolCallCard,
)
from shunya.tui.widgets.logo import SPINNER_FRAMES

FLUSH_INTERVAL = 0.05


@dataclass
class _TurnWidgets:
    """Widgets belonging to a single in-flight assistant turn."""

    user_message: Horizontal
    container: Vertical
    stream: Vertical
    body: ShunyaMarkdown | None
    meta: Static
    attachments: Static | None = None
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


class TurnsMixin:
    """Assistant turn execution, streaming flush, approvals, and compaction."""

    @work(exclusive=True, group="chat")
    async def _run_compact(self, instructions: str | None) -> None:
        self._compacting = True
        self._compact_start = time.monotonic()
        self.query_one("#input-panel", Horizontal).add_class("busy")
        prompt_input = self.query_one("#prompt", PromptInput)
        prompt_input.disabled = True
        self._set_input_status(
            Content.assemble(
                (f"{SPINNER_FRAMES[0]} ", "$primary"), ("compacting", "$text-muted")
            ),
            Content.assemble(("esc stop", "$text-muted")),
        )
        try:
            result = await self.session.compact(instructions)
        except asyncio.CancelledError:
            if self.is_running and self.is_mounted:
                await self._post_notice("compaction cancelled")
            raise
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
            self._compacting = False
            self._compact_start = 0.0
            self._worker = None
            if self.is_running and self.is_mounted:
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
            if self.session.last_persist_error:
                await self._post_notice(
                    f"Failed to save session: {self.session.last_persist_error}"
                )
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
                if turn.widgets.attachments is not None:
                    await turn.widgets.attachments.remove()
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
            if not self._compacting:
                return
            self._spinner_index += 1
            frame = SPINNER_FRAMES[(self._spinner_index // 3) % len(SPINNER_FRAMES)]
            elapsed = time.monotonic() - self._compact_start
            self._set_input_status(
                Content.assemble((f"{frame} ", "$primary"), ("compacting", "$text-muted")),
                Content.assemble(
                    (fmt_elapsed(elapsed), "$text-muted"),
                    (" · ", "$text-muted"),
                    ("esc stop", "$text-muted"),
                ),
            )
            return
        self._spinner_index += 1
        frame = SPINNER_FRAMES[(self._spinner_index // 3) % len(SPINNER_FRAMES)]
        elapsed = time.monotonic() - turn.start
        turn_est_tokens = len(turn.total_text) // 4
        step_est_tokens = (len(turn.step_text) + len(turn.reasoning_text)) // 4
        phase = turn.phase

        right_parts: list[tuple[str, str]] = [(fmt_elapsed(elapsed), "$text-muted")]
        if turn_est_tokens > 0:
            right_parts.extend(
                [(" · ", "$text-muted"), (f"{fmt_tokens(turn_est_tokens)} tok", "$text-muted")]
            )
        right_parts.extend([(" · ", "$text-muted"), ("esc stop", "$text-muted")])
        phase_style = "$warning" if turn.phase.startswith("retrying") else "$text-muted"
        self._set_input_status(
            Content.assemble((f"{frame} ", "$primary"), (phase, phase_style)),
            Content.assemble(*right_parts),
        )

        self._update_context_usage(extra=step_est_tokens)
