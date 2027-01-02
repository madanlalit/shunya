"""Multi-step agent loop and conversation state for shunya."""

from __future__ import annotations

import json
import math
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from shunya.config import DEFAULT_CONTEXT_WINDOW
from shunya.core.client import LLMClient, TokenUsage, ToolCall
from shunya.core.compaction import (
    DEFAULT_KEEP_RECENT_TOKENS,
    DEFAULT_RESERVE_TOKENS,
    CompactionResult,
    estimate_messages_tokens,
    extract_compaction_summary,
    find_cut_point,
    find_manual_cut_point,
    format_compaction_message,
    should_compact,
    summarize_messages,
)
from shunya.core.context import build_system_prompt
from shunya.core.permissions import ApprovalCallback, PermissionGate
from shunya.core.sessions import LoadedSession, SessionStore, ToolReplayMeta
from shunya.core.tools import BASH_TOOL_NAME, BASH_TOOL_SCHEMA, ToolResult, run_bash


@dataclass(frozen=True)
class ToolCallStarted:
    """Emitted right before executing an approved bash command."""

    call_id: str
    command: str


@dataclass(frozen=True)
class ToolCallFinished:
    """Emitted after a bash command completes, fails validation, or is denied."""

    call_id: str
    command: str
    result: ToolResult
    duration_s: float


@dataclass(frozen=True)
class MaxTurnsReached:
    """Emitted when the agent hits max_turns before receiving a final reply."""

    limit: int


@dataclass(frozen=True)
class CompactionStarted:
    """Emitted right before running automatic context compaction."""


@dataclass(frozen=True)
class CompactionFinished:
    """Emitted after automatic context compaction completes."""

    result: CompactionResult


@dataclass(frozen=True)
class CompactionFailed:
    """Emitted when automatic context compaction fails (turn continues)."""

    error: str


@dataclass(frozen=True)
class RequestRetrying:
    """Emitted when an API request fails transiently and will be retried."""

    attempt: int
    max_retries: int
    delay_s: float
    reason: str


AgentEvent = (
    ToolCallStarted
    | ToolCallFinished
    | MaxTurnsReached
    | CompactionStarted
    | CompactionFinished
    | CompactionFailed
    | RequestRetrying
)


def _add_usage(a: TokenUsage, b: TokenUsage) -> TokenUsage:
    return TokenUsage(
        prompt_tokens=a.prompt_tokens + b.prompt_tokens,
        completion_tokens=a.completion_tokens + b.completion_tokens,
        total_tokens=a.total_tokens + b.total_tokens,
        cached_tokens=a.cached_tokens + b.cached_tokens,
    )


def _assistant_tool_calls_message(
    content: str, tool_calls: tuple[ToolCall, ...]
) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": content or None,
        "tool_calls": [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.name, "arguments": tc.arguments},
            }
            for tc in tool_calls
        ],
    }


def _parse_bash_args(raw_args: str) -> tuple[str, int | float | None] | ToolResult:
    try:
        parsed = json.loads(raw_args) if raw_args.strip() else {}
    except json.JSONDecodeError as exc:
        return ToolResult(
            output=f"Error: invalid JSON arguments for {BASH_TOOL_NAME}: {exc}",
            is_error=True,
        )
    if not isinstance(parsed, dict):
        return ToolResult(
            output=f"Error: arguments for {BASH_TOOL_NAME} must be a JSON object.",
            is_error=True,
        )
    command = parsed.get("command")
    if not isinstance(command, str) or not command.strip():
        return ToolResult(
            output="Error: 'command' must be a non-empty string.",
            is_error=True,
        )
    timeout = parsed.get("timeout")
    if timeout is not None and (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
    ):
        return ToolResult(
            output="Error: 'timeout' must be a finite number of seconds.",
            is_error=True,
        )
    return command, timeout


@dataclass
class AgentSession:
    """Holds conversation history and runs the multi-step bash agent loop."""

    client: LLMClient
    model: str
    cwd: Path = field(default_factory=Path.cwd)
    tools_enabled: bool = True
    permissions: PermissionGate = field(default_factory=PermissionGate)
    max_turns: int | None = None
    system_prompt: str = ""
    store: SessionStore | None = None
    context_window: int = DEFAULT_CONTEXT_WINDOW
    reasoning_effort: str | None = None
    reserve_tokens: int = DEFAULT_RESERVE_TOKENS
    keep_recent_tokens: int = DEFAULT_KEEP_RECENT_TOKENS
    auto_compact: bool = True
    messages: list[dict[str, Any]] = field(init=False)
    usage: TokenUsage = field(default_factory=TokenUsage, init=False)
    last_usage: TokenUsage = field(default_factory=TokenUsage, init=False)
    last_turn_usage: TokenUsage = field(default_factory=TokenUsage, init=False)
    last_persist_error: str | None = field(default=None, init=False)
    last_summary: str | None = field(default=None, init=False)
    _fallback_affinity: str = field(
        default_factory=lambda: uuid.uuid4().hex, init=False
    )

    @property
    def cache_key(self) -> str:
        """Stable per-session identifier sent as x-session-affinity for KV caching."""
        if self.store is not None and self.store.session_id:
            return self.store.session_id
        return self._fallback_affinity

    def __post_init__(self) -> None:
        self.cwd = self.cwd.resolve()
        if not self.system_prompt:
            self.system_prompt = build_system_prompt(
                self.cwd, tools_enabled=self.tools_enabled
            )
        self.messages = [{"role": "system", "content": self.system_prompt}]
        if self.store is not None and self.store.path is None:
            self.store.start_new(
                cwd=self.cwd,
                model=self.model,
                system_prompt=self.system_prompt,
            )

    @classmethod
    def from_loaded(
        cls,
        loaded: LoadedSession,
        *,
        client: LLMClient,
        model: str | None = None,
        cwd: Path | None = None,
        tools_enabled: bool = True,
        permissions: PermissionGate | None = None,
        max_turns: int | None = None,
        store: SessionStore | None = None,
        context_window: int = DEFAULT_CONTEXT_WINDOW,
        reasoning_effort: str | None = None,
    ) -> AgentSession:
        """Resume an AgentSession from a previously persisted LoadedSession."""
        resolved_model = model or loaded.model
        resolved_cwd = (cwd or Path(loaded.cwd) if loaded.cwd else Path.cwd()).resolve()
        if store is not None:
            store.attach(loaded)
        session = cls(
            client=client,
            model=resolved_model,
            cwd=resolved_cwd,
            tools_enabled=tools_enabled,
            permissions=permissions or PermissionGate(),
            max_turns=max_turns,
            system_prompt=loaded.system_prompt,
            store=store,
            context_window=context_window,
            reasoning_effort=reasoning_effort,
        )
        if loaded.messages:
            session.messages = list(loaded.messages)
        session.usage = loaded.usage
        session.last_usage = loaded.last_usage
        session.last_turn_usage = TokenUsage()
        session.last_summary = loaded.last_summary
        return session

    def reset(self) -> None:
        """Rebuild project context, clear history/counters, and start a fresh session."""
        self.system_prompt = build_system_prompt(
            self.cwd, tools_enabled=self.tools_enabled
        )
        self.messages = [{"role": "system", "content": self.system_prompt}]
        self.usage = TokenUsage()
        self.last_usage = TokenUsage()
        self.last_turn_usage = TokenUsage()
        self.last_persist_error = None
        self.last_summary = None
        self._fallback_affinity = uuid.uuid4().hex
        self.permissions.reset()
        if self.store is not None:
            self.store.start_new(
                cwd=self.cwd,
                model=self.model,
                system_prompt=self.system_prompt,
            )

    def _persist_turn(
        self,
        turn_start: int,
        tool_meta: list[ToolReplayMeta],
        reasoning_by_offset: dict[int, str],
    ) -> None:
        if self.store is None:
            return
        try:
            self.store.append_turn(
                self.messages[turn_start:],
                usage=self.usage,
                last_usage=self.last_usage,
                tool_meta=tool_meta,
                reasoning_by_offset=reasoning_by_offset,
            )
            self.last_persist_error = None
        except OSError as exc:
            self.last_persist_error = str(exc)

    def _context_tokens(self) -> int:
        reported = self.last_usage.prompt_tokens + self.last_usage.completion_tokens
        if reported > 0:
            return reported
        return estimate_messages_tokens(self.messages)

    async def compact(
        self,
        custom_instructions: str | None = None,
        *,
        manual: bool = True,
        keep_recent_tokens: int | None = None,
        on_event: Callable[[AgentEvent], None] | None = None,
    ) -> CompactionResult | None:
        """Summarize older messages into a compaction checkpoint, keeping recent ones."""
        if len(self.messages) <= 2:
            return None

        system_msg = self.messages[0]
        active = self.messages[1:]
        prev_summary = self.last_summary
        if prev_summary is None:
            extracted = extract_compaction_summary(active[0])
            if extracted is not None:
                prev_summary = extracted
        if prev_summary is not None and extract_compaction_summary(active[0]) is not None:
            active = active[1:]

        budget = (
            self.keep_recent_tokens
            if keep_recent_tokens is None
            else keep_recent_tokens
        )
        cut = (
            find_manual_cut_point(active, keep_recent_tokens=budget)
            if manual
            else find_cut_point(active, keep_recent_tokens=budget)
        )
        if cut is None:
            return None

        to_summarize = active[:cut]
        kept = active[cut:]
        tokens_before = self._context_tokens()

        summary, sum_usage = await summarize_messages(
            self.client,
            self.model,
            to_summarize,
            previous_summary=prev_summary,
            custom_instructions=custom_instructions,
            on_retry=(
                (
                    lambda attempt, max_retries, delay_s, reason: on_event(
                        RequestRetrying(attempt, max_retries, delay_s, reason)
                    )
                )
                if on_event is not None
                else None
            ),
        )

        summary_msg = format_compaction_message(summary)
        self.messages = [system_msg, summary_msg, *kept]
        self.last_summary = summary
        self.usage = _add_usage(self.usage, sum_usage)
        tokens_after = estimate_messages_tokens(self.messages)
        self.last_usage = TokenUsage(
            prompt_tokens=tokens_after,
            completion_tokens=0,
            total_tokens=tokens_after,
        )

        if self.store is not None:
            try:
                self.store.append_compaction(
                    summary,
                    kept_count=len(kept),
                    tokens_before=tokens_before,
                    usage=self.usage,
                    last_usage=self.last_usage,
                )
                self.last_persist_error = None
            except OSError as exc:
                self.last_persist_error = str(exc)

        return CompactionResult(
            summary=summary,
            tokens_before=tokens_before,
            tokens_after=tokens_after,
            summarized_count=len(to_summarize),
            kept_count=len(kept),
        )

    async def ask(
        self,
        user_text: str,
        *,
        on_delta: Callable[[str], None] | None = None,
        on_reasoning: Callable[[str], None] | None = None,
        on_event: Callable[[AgentEvent], None] | None = None,
        confirm_command: ApprovalCallback | None = None,
    ) -> str:
        """Execute one user turn (with optional bash tool loop); roll back on failure."""
        if self.auto_compact and should_compact(
            self._context_tokens(),
            self.context_window,
            self.reserve_tokens,
        ):
            if on_event is not None:
                on_event(CompactionStarted())
            try:
                result = await self.compact(manual=False, on_event=on_event)
            except Exception as exc:  # noqa: BLE001 - auto-compact failure shouldn't block turn
                result = None
                if on_event is not None:
                    on_event(CompactionFailed(str(exc)))
            if result is not None and on_event is not None:
                on_event(CompactionFinished(result))

        turn_start = len(self.messages)
        prev_last_usage = self.last_usage
        turn_usage = TokenUsage()
        turn_tool_meta: list[ToolReplayMeta] = []
        turn_reasoning: dict[int, str] = {}
        self.messages.append({"role": "user", "content": user_text})
        tools = [BASH_TOOL_SCHEMA] if self.tools_enabled else None
        tool_choice = "auto" if self.tools_enabled else None

        step = 0
        try:
            while self.max_turns is None or step < self.max_turns:
                step += 1
                chat_kwargs: dict[str, Any] = {
                    "messages": self.messages,
                    "model": self.model,
                    "tools": tools,
                    "tool_choice": tool_choice,
                    "session_affinity": self.cache_key,
                    "on_delta": on_delta,
                }
                if self.reasoning_effort is not None:
                    chat_kwargs["reasoning_effort"] = self.reasoning_effort
                if on_reasoning is not None:
                    chat_kwargs["on_reasoning"] = on_reasoning
                if on_event is not None:
                    chat_kwargs["on_retry"] = (
                        lambda attempt, max_retries, delay_s, reason: on_event(
                            RequestRetrying(attempt, max_retries, delay_s, reason)
                        )
                    )
                reply = await self.client.chat(**chat_kwargs)
                turn_usage = _add_usage(turn_usage, reply.usage)
                if reply.usage.prompt_tokens > 0 or reply.usage.total_tokens > 0:
                    self.last_usage = reply.usage
                self.usage = _add_usage(self.usage, reply.usage)

                if not self.tools_enabled or not reply.tool_calls:
                    offset = len(self.messages) - turn_start
                    if reply.reasoning:
                        turn_reasoning[offset] = reply.reasoning
                    self.messages.append({"role": "assistant", "content": reply.content})
                    self.last_turn_usage = turn_usage
                    self._persist_turn(turn_start, turn_tool_meta, turn_reasoning)
                    return reply.content

                offset = len(self.messages) - turn_start
                if reply.reasoning:
                    turn_reasoning[offset] = reply.reasoning
                self.messages.append(
                    _assistant_tool_calls_message(reply.content, reply.tool_calls)
                )

                for tc in reply.tool_calls:
                    result, meta = await self._execute_tool_call(
                        tc,
                        on_event=on_event,
                        confirm_command=confirm_command,
                    )
                    turn_tool_meta.append(meta)
                    self.messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": result.output,
                        }
                    )

            assert self.max_turns is not None
            if on_event is not None:
                on_event(MaxTurnsReached(limit=self.max_turns))
            notice = f"Stopped after reaching max turns ({self.max_turns})."
            self.messages.append({"role": "assistant", "content": notice})
            self.last_turn_usage = turn_usage
            self._persist_turn(turn_start, turn_tool_meta, turn_reasoning)
            return notice
        except BaseException:
            # Keep conversation history free of dangling assistant.tool_calls.
            del self.messages[turn_start:]
            self.last_usage = prev_last_usage
            raise

    async def _execute_tool_call(
        self,
        tc: ToolCall,
        *,
        on_event: Callable[[AgentEvent], None] | None,
        confirm_command: ApprovalCallback | None,
    ) -> tuple[ToolResult, ToolReplayMeta]:
        if tc.name != BASH_TOOL_NAME:
            result = ToolResult(
                output=f"Error: unknown tool {tc.name!r}. Only '{BASH_TOOL_NAME}' is available.",
                is_error=True,
            )
            label = tc.name or "?"
            if on_event is not None:
                on_event(ToolCallFinished(tc.id, label, result, 0.0))
            return result, ToolReplayMeta(call_id=tc.id, command=label, is_error=True)

        parsed = _parse_bash_args(tc.arguments)
        if isinstance(parsed, ToolResult):
            if on_event is not None:
                on_event(ToolCallFinished(tc.id, BASH_TOOL_NAME, parsed, 0.0))
            return parsed, ToolReplayMeta(
                call_id=tc.id, command=BASH_TOOL_NAME, is_error=True
            )

        command, timeout = parsed
        allowed, reason = await self.permissions.authorize(
            command,
            self.cwd,
            prompt_fn=confirm_command,
        )
        if not allowed:
            result = ToolResult(output=reason or "Command denied.", is_error=True)
            if on_event is not None:
                on_event(ToolCallFinished(tc.id, command, result, 0.0))
            return result, ToolReplayMeta(
                call_id=tc.id, command=command, is_error=True
            )

        if on_event is not None:
            on_event(ToolCallStarted(tc.id, command))

        start = time.monotonic()
        result = await run_bash(command, cwd=self.cwd, timeout=timeout)
        duration_s = time.monotonic() - start

        if on_event is not None:
            on_event(ToolCallFinished(tc.id, command, result, duration_s))
        return result, ToolReplayMeta(
            call_id=tc.id,
            command=command,
            is_error=result.is_error,
            exit_code=result.exit_code,
            duration_s=duration_s,
        )
