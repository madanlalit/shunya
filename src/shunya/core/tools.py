"""Single bash execution tool for shunya."""

from __future__ import annotations

import asyncio
import math
import os
import shutil
import signal
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

BASH_TOOL_NAME = "bash"
DEFAULT_TIMEOUT = 60
MIN_TIMEOUT = 1
MAX_TIMEOUT = 300
MAX_OUTPUT_CHARS = 20_000
MAX_STREAM_BYTES = MAX_OUTPUT_CHARS * 4
STREAM_CHUNK_BYTES = 16_384
TERM_GRACE_SECONDS = 2.0

BASH_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": BASH_TOOL_NAME,
        "description": "Execute a bash command in the workspace directory.",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The bash command to run.",
                },
                "timeout": {
                    "type": "integer",
                    "description": (
                        f"Optional timeout in seconds "
                        f"({MIN_TIMEOUT}-{MAX_TIMEOUT}, default {DEFAULT_TIMEOUT})."
                    ),
                },
            },
            "required": ["command"],
        },
    },
}


@dataclass(frozen=True)
class ToolResult:
    """Normalized result returned from executing a bash command."""

    output: str
    is_error: bool = False
    exit_code: int | None = None


def resolve_bash_executable() -> str:
    """Locate bash, falling back to /bin/sh."""
    return shutil.which("bash") or "/bin/sh"


def truncate_output(text: str, max_chars: int = MAX_OUTPUT_CHARS) -> str:
    """Keep head and tail of oversized output with a clear truncation marker."""
    if len(text) <= max_chars:
        return text
    dropped = len(text) - max_chars
    head = int(max_chars * 0.65)
    tail = max_chars - head
    return (
        f"{text[:head]}"
        f"\n\n... [truncated {dropped} chars] ...\n\n"
        f"{text[-tail:]}"
    )


def clamp_timeout(timeout: int | float | None) -> int:
    """Validate and clamp a command timeout to [MIN_TIMEOUT, MAX_TIMEOUT]."""
    if timeout is None or isinstance(timeout, bool):
        return DEFAULT_TIMEOUT
    if isinstance(timeout, float) and not math.isfinite(timeout):
        return DEFAULT_TIMEOUT
    value = int(timeout)
    return max(MIN_TIMEOUT, min(MAX_TIMEOUT, value))


def _signal_process_group(pid: int, sig: int) -> None:
    if hasattr(os, "killpg"):
        with suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(pid, sig)


async def _terminate_process(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is not None:
        return

    if hasattr(os, "killpg"):
        _signal_process_group(proc.pid, signal.SIGTERM)
    else:
        with suppress(ProcessLookupError):
            proc.terminate()

    try:
        await asyncio.wait_for(proc.wait(), timeout=TERM_GRACE_SECONDS)
    except TimeoutError:
        if hasattr(os, "killpg"):
            _signal_process_group(proc.pid, signal.SIGKILL)
        else:
            with suppress(ProcessLookupError):
                proc.kill()
        with suppress(TimeoutError, ProcessLookupError):
            await asyncio.wait_for(proc.wait(), timeout=TERM_GRACE_SECONDS)


class _BoundedBuffer:
    """Accumulates bytes keeping bounded head and rolling tail in memory."""

    def __init__(self, max_bytes: int = MAX_STREAM_BYTES) -> None:
        self._head_limit = int(max_bytes * 0.65)
        self._tail_limit = max_bytes - self._head_limit
        self._head = bytearray()
        self._tail = bytearray()
        self.dropped = 0

    def append(self, chunk: bytes) -> None:
        if not chunk:
            return
        head_space = self._head_limit - len(self._head)
        if head_space > 0:
            take = min(head_space, len(chunk))
            self._head.extend(chunk[:take])
            chunk = chunk[take:]
        if not chunk:
            return
        if self._tail_limit == 0:
            self.dropped += len(chunk)
            return
        self._tail.extend(chunk)
        overflow = len(self._tail) - self._tail_limit
        if overflow > 0:
            del self._tail[:overflow]
            self.dropped += overflow

    def decode(self) -> str:
        head_text = self._head.decode("utf-8", errors="replace")
        if not self._tail:
            return head_text
        tail_text = self._tail.decode("utf-8", errors="replace")
        if self.dropped > 0:
            return f"{head_text}\n\n... [truncated {self.dropped} bytes] ...\n\n{tail_text}"
        return head_text + tail_text


async def _drain_stream(
    stream: asyncio.StreamReader | None,
    buf: _BoundedBuffer,
) -> None:
    if stream is None:
        return
    while True:
        chunk = await stream.read(STREAM_CHUNK_BYTES)
        if not chunk:
            break
        buf.append(chunk)


def _format_output(
    stdout_text: str,
    stderr_text: str,
    exit_code: int | None,
    *,
    timed_out_after: int | None = None,
) -> str:
    parts: list[str] = []
    if stdout_text:
        parts.append(stdout_text.rstrip("\n"))
    if stderr_text:
        parts.append(f"[stderr]\n{stderr_text.rstrip()}")
    if timed_out_after is not None:
        parts.append(f"Command timed out after {timed_out_after}s and was terminated.")
    elif not parts:
        parts.append("(no output)")
    if timed_out_after is None and exit_code is not None and exit_code != 0:
        parts.append(f"[exit code: {exit_code}]")
    return truncate_output("\n\n".join(parts))


async def run_bash(
    command: str,
    cwd: Path,
    timeout: int | float | None = DEFAULT_TIMEOUT,
) -> ToolResult:
    """Run a command via bash in cwd with bounded capture and cleanup."""
    if not isinstance(command, str) or not command.strip():
        return ToolResult(output="Error: 'command' must be a non-empty string.", is_error=True)

    effective_timeout = clamp_timeout(timeout)
    executable = resolve_bash_executable()

    try:
        proc = await asyncio.create_subprocess_shell(
            command,
            executable=executable,
            cwd=cwd,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=(os.name != "nt"),
        )
    except OSError as exc:
        return ToolResult(output=f"Error launching bash: {exc}", is_error=True)

    stdout_buf = _BoundedBuffer()
    stderr_buf = _BoundedBuffer()
    stdout_task = asyncio.create_task(_drain_stream(proc.stdout, stdout_buf))
    stderr_task = asyncio.create_task(_drain_stream(proc.stderr, stderr_buf))
    wait_task = asyncio.create_task(proc.wait())

    try:
        await asyncio.wait_for(
            asyncio.gather(stdout_task, stderr_task, wait_task),
            timeout=effective_timeout,
        )
    except TimeoutError:
        await _terminate_process(proc)
        for task in (stdout_task, stderr_task, wait_task):
            task.cancel()
        with suppress(BaseException):
            await asyncio.gather(
                stdout_task, stderr_task, wait_task, return_exceptions=True
            )
        return ToolResult(
            output=_format_output(
                stdout_buf.decode(),
                stderr_buf.decode(),
                proc.returncode,
                timed_out_after=effective_timeout,
            ),
            is_error=True,
            exit_code=proc.returncode,
        )
    except asyncio.CancelledError:
        try:
            await asyncio.shield(_terminate_process(proc))
        finally:
            for task in (stdout_task, stderr_task, wait_task):
                task.cancel()
            with suppress(BaseException):
                await asyncio.shield(
                    asyncio.gather(
                        stdout_task, stderr_task, wait_task, return_exceptions=True
                    )
                )
        raise

    code = proc.returncode if proc.returncode is not None else 0
    return ToolResult(
        output=_format_output(stdout_buf.decode(), stderr_buf.decode(), code),
        is_error=(code != 0),
        exit_code=code,
    )
