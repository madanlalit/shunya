"""Single bash execution tool for shunya."""

from __future__ import annotations

import asyncio
import math
import os
import shutil
import signal
import tempfile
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


def truncate_output(
    text: str,
    max_chars: int = MAX_OUTPUT_CHARS,
    *,
    spill_paths: list[Path] | None = None,
) -> str:
    """Keep head and tail of oversized output with a clear truncation marker."""
    if len(text) <= max_chars:
        return text
    dropped = len(text) - max_chars
    head = int(max_chars * 0.65)
    tail = max_chars - head
    marker = f"\n\n... [truncated {dropped} chars"
    paths = [str(path) for path in spill_paths or [] if path is not None]
    if paths:
        marker += f"; full output saved to {', '.join(paths)}"
    marker += "] ...\n\n"
    return f"{text[:head]}{marker}{text[-tail:]}"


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
    """Accumulates bytes keeping bounded head and rolling tail in memory.

    Once the stream exceeds ``spill_after_bytes`` the complete output is also
    written to a temporary file so the truncation marker can point at it.
    """

    def __init__(
        self,
        max_bytes: int = MAX_STREAM_BYTES,
        spill_after_bytes: int = MAX_OUTPUT_CHARS,
    ) -> None:
        self._max_bytes = max_bytes
        self._spill_after_bytes = max(1, min(spill_after_bytes, max_bytes))
        self._head_limit = int(max_bytes * 0.65)
        self._tail_limit = max_bytes - self._head_limit
        self._head = bytearray()
        self._tail = bytearray()
        self._spill_path: Path | None = None
        self._spill_fh: Any | None = None
        self._seen = 0
        self.dropped = 0

    @property
    def spill_path(self) -> Path | None:
        return self._spill_path

    def _start_spill(self) -> None:
        if self._spill_fh is not None:
            return
        try:
            fd, raw_path = tempfile.mkstemp(prefix="shunya-bash-", suffix=".log")
            self._spill_path = Path(raw_path)
            self._spill_fh = os.fdopen(fd, "wb")
        except OSError:
            self._spill_path = None
            self._spill_fh = None
            return
        try:
            self._spill_fh.write(bytes(self._head))
            self._spill_fh.write(bytes(self._tail))
        except OSError:
            self._close_spill(remove=False)

    def _write_spill(self, chunk: bytes) -> None:
        fh = self._spill_fh
        if fh is None:
            return
        try:
            fh.write(chunk)
        except OSError:
            self._close_spill(remove=False)

    def _close_spill(self, *, remove: bool) -> None:
        fh = self._spill_fh
        self._spill_fh = None
        if fh is not None:
            with suppress(OSError):
                fh.close()
        if remove and self._spill_path is not None:
            with suppress(OSError):
                self._spill_path.unlink()
            self._spill_path = None

    def close(self, *, remove: bool = False) -> None:
        """Close the spill file (optionally deleting it)."""
        self._close_spill(remove=remove)

    def append(self, chunk: bytes) -> None:
        if not chunk:
            return
        self._seen += len(chunk)
        if self._spill_fh is None and self._seen > self._spill_after_bytes:
            self._start_spill()
        if self._spill_fh is not None:
            self._write_spill(chunk)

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
        """Return the in-memory head and tail (full output lives in the spill file)."""
        head_text = self._head.decode("utf-8", errors="replace")
        if not self._tail:
            return head_text
        tail_text = self._tail.decode("utf-8", errors="replace")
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
    stdout_buf: _BoundedBuffer,
    stderr_buf: _BoundedBuffer,
    exit_code: int | None,
    *,
    timed_out_after: int | None = None,
) -> str:
    parts: list[str] = []
    stdout_text = stdout_buf.decode()
    stderr_text = stderr_buf.decode()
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
    spill_paths = [
        buf.spill_path
        for buf in (stdout_buf, stderr_buf)
        if buf.spill_path is not None
    ]
    dropped_bytes = stdout_buf.dropped + stderr_buf.dropped
    combined = "\n\n".join(parts)
    if len(combined) <= MAX_OUTPUT_CHARS and dropped_bytes == 0:
        # Output fit within the char limit; drop any unused spill files.
        stdout_buf.close(remove=True)
        stderr_buf.close(remove=True)
        return combined
    if len(combined) <= MAX_OUTPUT_CHARS and dropped_bytes > 0:
        note = f"\n\n... [dropped {dropped_bytes} bytes in memory"
        if spill_paths:
            note += f"; full output saved to {', '.join(str(p) for p in spill_paths)}"
        note += "] ..."
        return combined + note
    return truncate_output(combined, spill_paths=spill_paths)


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

    def _finish_buffers(*, remove: bool = False) -> None:
        stdout_buf.close(remove=remove)
        stderr_buf.close(remove=remove)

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
        _finish_buffers()
        return ToolResult(
            output=_format_output(
                stdout_buf,
                stderr_buf,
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
            _finish_buffers(remove=True)
        raise

    _finish_buffers()
    code = proc.returncode if proc.returncode is not None else 0
    return ToolResult(
        output=_format_output(stdout_buf, stderr_buf, code),
        is_error=(code != 0),
        exit_code=code,
    )
