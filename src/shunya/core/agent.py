"""Multi-step agent loop and conversation state for shunya."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from shunya.core.client import LLMClient, TokenUsage, ToolCall
from shunya.core.context import build_system_prompt
from shunya.core.permissions import ApprovalCallback, PermissionGate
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


AgentEvent = ToolCallStarted | ToolCallFinished | MaxTurnsReached


def _add_usage(a: TokenUsage, b: TokenUsage) -> TokenUsage:
    return TokenUsage(
        prompt_tokens=a.prompt_tokens + b.prompt_tokens,
        completion_tokens=a.completion_tokens + b.completion_tokens,
        total_tokens=a.total_tokens + b.total_tokens,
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
    messages: list[dict[str, Any]] = field(init=False)
    usage: TokenUsage = field(default_factory=TokenUsage, init=False)
    last_usage: TokenUsage = field(default_factory=TokenUsage, init=False)
    last_turn_usage: TokenUsage = field(default_factory=TokenUsage, init=False)

    def __post_init__(self) -> None:
        self.cwd = self.cwd.resolve()
        if not self.system_prompt:
            self.system_prompt = build_system_prompt(
                self.cwd, tools_enabled=self.tools_enabled
            )
        self.messages = [{"role": "system", "content": self.system_prompt}]

    def reset(self) -> None:
        """Rebuild project context and clear conversation history and counters."""
        self.system_prompt = build_system_prompt(
            self.cwd, tools_enabled=self.tools_enabled
        )
        self.messages = [{"role": "system", "content": self.system_prompt}]
        self.usage = TokenUsage()
        self.last_usage = TokenUsage()
        self.last_turn_usage = TokenUsage()
        self.permissions.reset()

    async def ask(
        self,
        user_text: str,
        *,
        on_delta: Callable[[str], None] | None = None,
        on_event: Callable[[AgentEvent], None] | None = None,
        confirm_command: ApprovalCallback | None = None,
    ) -> str:
        """Execute one user turn (with optional bash tool loop); roll back on failure."""
        turn_start = len(self.messages)
        turn_usage = TokenUsage()
        self.messages.append({"role": "user", "content": user_text})
        tools = [BASH_TOOL_SCHEMA] if self.tools_enabled else None
        tool_choice = "auto" if self.tools_enabled else None

        step = 0
        try:
            while self.max_turns is None or step < self.max_turns:
                step += 1
                reply = await self.client.chat(
                    messages=self.messages,
                    model=self.model,
                    tools=tools,
                    tool_choice=tool_choice,
                    on_delta=on_delta,
                )
                turn_usage = _add_usage(turn_usage, reply.usage)
                if reply.usage.prompt_tokens > 0 or reply.usage.total_tokens > 0:
                    self.last_usage = reply.usage
                self.usage = _add_usage(self.usage, reply.usage)

                if not self.tools_enabled or not reply.tool_calls:
                    self.messages.append({"role": "assistant", "content": reply.content})
                    self.last_turn_usage = turn_usage
                    return reply.content

                self.messages.append(
                    _assistant_tool_calls_message(reply.content, reply.tool_calls)
                )

                for tc in reply.tool_calls:
                    result = await self._execute_tool_call(
                        tc,
                        on_event=on_event,
                        confirm_command=confirm_command,
                    )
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
            return notice
        except BaseException:
            # Keep conversation history free of dangling assistant.tool_calls.
            del self.messages[turn_start:]
            raise

    async def _execute_tool_call(
        self,
        tc: ToolCall,
        *,
        on_event: Callable[[AgentEvent], None] | None,
        confirm_command: ApprovalCallback | None,
    ) -> ToolResult:
        if tc.name != BASH_TOOL_NAME:
            result = ToolResult(
                output=f"Error: unknown tool {tc.name!r}. Only '{BASH_TOOL_NAME}' is available.",
                is_error=True,
            )
            if on_event is not None:
                on_event(ToolCallFinished(tc.id, tc.name or "?", result, 0.0))
            return result

        parsed = _parse_bash_args(tc.arguments)
        if isinstance(parsed, ToolResult):
            if on_event is not None:
                on_event(ToolCallFinished(tc.id, BASH_TOOL_NAME, parsed, 0.0))
            return parsed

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
            return result

        if on_event is not None:
            on_event(ToolCallStarted(tc.id, command))

        start = time.monotonic()
        result = await run_bash(command, cwd=self.cwd, timeout=timeout)
        duration_s = time.monotonic() - start

        if on_event is not None:
            on_event(ToolCallFinished(tc.id, command, result, duration_s))
        return result
