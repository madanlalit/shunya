"""Append-only JSONL session persistence under ~/.shunya/sessions/."""

from __future__ import annotations

import json
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from shunya.config import SESSIONS_DIR
from shunya.core.client import TokenUsage, parse_non_negative_int
from shunya.core.compaction import format_compaction_message

SESSION_VERSION = 1
MAX_TITLE_LEN = 64


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _short_title(text: str, max_len: int = MAX_TITLE_LEN) -> str:
    compact = " ".join(text.strip().splitlines())
    if len(compact) <= max_len:
        return compact
    return compact[: max_len - 1] + "…"


def _usage_to_dict(usage: TokenUsage) -> dict[str, int]:
    return {
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens,
        "cached_tokens": usage.cached_tokens,
    }


def _usage_from_dict(raw: Any) -> TokenUsage:
    if not isinstance(raw, dict):
        return TokenUsage()
    prompt = parse_non_negative_int(raw.get("prompt_tokens"))
    completion = parse_non_negative_int(raw.get("completion_tokens"))
    total = parse_non_negative_int(raw.get("total_tokens")) or (prompt + completion)
    cached = parse_non_negative_int(raw.get("cached_tokens"))
    return TokenUsage(
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=total,
        cached_tokens=cached,
    )


@dataclass(frozen=True)
class ToolReplayMeta:
    """Metadata saved alongside a tool message for faithful TUI replay."""

    call_id: str
    command: str
    is_error: bool = False
    exit_code: int | None = None
    duration_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "call_id": self.call_id,
            "command": self.command,
            "is_error": self.is_error,
            "exit_code": self.exit_code,
            "duration_s": self.duration_s,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ToolReplayMeta:
        return cls(
            call_id=str(raw.get("call_id") or ""),
            command=str(raw.get("command") or ""),
            is_error=bool(raw.get("is_error", False)),
            exit_code=raw.get("exit_code"),
            duration_s=float(raw.get("duration_s") or 0.0),
        )


@dataclass(frozen=True)
class SessionSummary:
    """Compact summary row for listing and picking past sessions."""

    id: str
    path: Path
    cwd: str
    model: str
    created_at: str
    updated_at: str
    title: str
    message_count: int
    total_tokens: int


@dataclass
class LoadedSession:
    """Full state reconstructed from a session JSONL file."""

    id: str
    path: Path
    cwd: str
    model: str
    system_prompt: str
    messages: list[dict[str, Any]]
    usage: TokenUsage = field(default_factory=TokenUsage)
    last_usage: TokenUsage = field(default_factory=TokenUsage)
    tool_meta: dict[str, deque[ToolReplayMeta]] = field(default_factory=dict)
    reasoning_by_index: dict[int, str] = field(default_factory=dict)
    last_summary: str | None = None
    raw_message_count: int = 0


class SessionError(ValueError):
    """Raised when a requested session cannot be found or loaded."""


class SessionStore:
    """Manages creating, appending, listing, and loading JSONL session files."""

    def __init__(self, directory: Path = SESSIONS_DIR) -> None:
        self.directory = directory
        self.session_id: str | None = None
        self.path: Path | None = None
        self._header_written = False
        self._cwd: str = ""
        self._model: str = ""
        self._system_prompt: str = ""
        self._created_at: str = ""
        self._raw_message_count: int = 0

    def start_new(self, *, cwd: Path, model: str, system_prompt: str) -> None:
        """Prepare a new lazy session (directory/file created on first saved turn)."""
        now = datetime.now().astimezone()
        self.session_id = uuid.uuid4().hex[:8]
        stamp = now.strftime("%Y%m%d-%H%M%S")
        self.path = self.directory / f"{stamp}_{self.session_id}.jsonl"
        self._header_written = False
        self._cwd = str(cwd.resolve())
        self._model = model
        self._system_prompt = system_prompt
        self._created_at = now.isoformat(timespec="seconds")
        self._raw_message_count = 0

    def attach(self, loaded: LoadedSession) -> None:
        """Continue appending to an existing loaded session file."""
        self.session_id = loaded.id
        self.path = loaded.path
        self._header_written = True
        self._cwd = loaded.cwd
        self._model = loaded.model
        self._system_prompt = loaded.system_prompt
        self._created_at = ""
        self._raw_message_count = loaded.raw_message_count

    def append_turn(
        self,
        new_messages: list[dict[str, Any]],
        *,
        usage: TokenUsage,
        last_usage: TokenUsage,
        tool_meta: list[ToolReplayMeta] | None = None,
        reasoning_by_offset: dict[int, str] | None = None,
    ) -> None:
        """Append one completed turn's messages and usage totals as JSONL lines."""
        if not new_messages or self.path is None or self.session_id is None:
            return

        self.directory.mkdir(parents=True, exist_ok=True)
        ts = _now_iso()
        records: list[dict[str, Any]] = []

        if not self._header_written:
            records.append(
                {
                    "type": "session",
                    "version": SESSION_VERSION,
                    "id": self.session_id,
                    "created_at": self._created_at or ts,
                    "cwd": self._cwd,
                    "model": self._model,
                    "system_prompt": self._system_prompt,
                }
            )

        meta_by_id: dict[str, deque[ToolReplayMeta]] = {}
        for item in tool_meta or []:
            meta_by_id.setdefault(item.call_id, deque()).append(item)

        for offset, msg in enumerate(new_messages):
            rec: dict[str, Any] = {
                "type": "message",
                "ts": ts,
                "message": msg,
            }
            if msg.get("role") == "tool":
                call_id = str(msg.get("tool_call_id") or "")
                pending = meta_by_id.get(call_id)
                if pending:
                    rec["meta"] = pending.popleft().to_dict()
            elif (
                msg.get("role") == "assistant"
                and reasoning_by_offset
                and reasoning_by_offset.get(offset)
            ):
                rec["reasoning"] = reasoning_by_offset[offset]
            records.append(rec)

        records.append(
            {
                "type": "usage",
                "ts": ts,
                "usage": _usage_to_dict(usage),
                "last_usage": _usage_to_dict(last_usage),
            }
        )

        payload = "".join(
            json.dumps(rec, ensure_ascii=False) + "\n" for rec in records
        )
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
        self._header_written = True
        self._raw_message_count += len(new_messages)

    def append_compaction(
        self,
        summary: str,
        *,
        kept_count: int,
        tokens_before: int,
        usage: TokenUsage,
        last_usage: TokenUsage,
    ) -> None:
        """Append a non-destructive compaction checkpoint to the JSONL log."""
        if not self._header_written or self.path is None:
            return
        first_kept_index = max(0, self._raw_message_count - max(0, kept_count))
        ts = _now_iso()
        records = [
            {
                "type": "compaction",
                "ts": ts,
                "summary": summary,
                "first_kept_index": first_kept_index,
                "tokens_before": tokens_before,
            },
            {
                "type": "usage",
                "ts": ts,
                "usage": _usage_to_dict(usage),
                "last_usage": _usage_to_dict(last_usage),
            },
        ]
        payload = "".join(
            json.dumps(rec, ensure_ascii=False) + "\n" for rec in records
        )
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()

    def _read_summary(self, path: Path) -> SessionSummary | None:
        try:
            with path.open("r", encoding="utf-8") as fh:
                first_line = fh.readline()
                if not first_line:
                    return None
                try:
                    header = json.loads(first_line)
                except json.JSONDecodeError:
                    return None
                if not isinstance(header, dict) or header.get("type") != "session":
                    return None

                session_id = str(header.get("id") or path.stem)
                created_at = str(header.get("created_at") or "")
                updated_at = created_at
                cwd = str(header.get("cwd") or "")
                model = str(header.get("model") or "")
                title = ""
                message_count = 0
                total_tokens = 0

                for line in fh:
                    if not line.strip():
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(rec, dict):
                        continue
                    ts = rec.get("ts")
                    if ts:
                        updated_at = str(ts)
                    rtype = rec.get("type")
                    if rtype == "message":
                        msg = rec.get("message")
                        if not isinstance(msg, dict):
                            continue
                        message_count += 1
                        if not title and msg.get("role") == "user":
                            content = msg.get("content")
                            if isinstance(content, str) and content.strip():
                                title = _short_title(content)
                    elif rtype == "usage":
                        usage = _usage_from_dict(rec.get("usage"))
                        total_tokens = usage.total_tokens
        except OSError:
            return None

        if not title:
            title = "(empty)"
        return SessionSummary(
            id=session_id,
            path=path,
            cwd=cwd,
            model=model,
            created_at=created_at,
            updated_at=updated_at,
            title=title,
            message_count=message_count,
            total_tokens=total_tokens,
        )

    def list_sessions(
        self,
        *,
        cwd: Path | None = None,
        limit: int = 20,
    ) -> list[SessionSummary]:
        """Return newest-first summaries, optionally filtered to cwd."""
        if not self.directory.is_dir():
            return []
        target_cwd = str(cwd.resolve()) if cwd is not None else None
        summaries: list[SessionSummary] = []
        for path in self.directory.glob("*.jsonl"):
            summary = self._read_summary(path)
            if summary is None:
                continue
            if target_cwd is not None and summary.cwd != target_cwd:
                continue
            summaries.append(summary)
        summaries.sort(
            key=lambda s: (s.updated_at, s.path.name),
            reverse=True,
        )
        return summaries[:limit]

    def resolve_path(self, ref: str | Path) -> Path:
        """Resolve a session file path, exact ID, or unique ID prefix."""
        candidate = Path(ref)
        if candidate.is_file():
            return candidate
        in_dir = self.directory / str(ref)
        if in_dir.is_file():
            return in_dir

        ref_str = str(ref).strip()
        if not ref_str:
            raise SessionError("Session reference must not be empty.")

        all_sessions = self.list_sessions(cwd=None, limit=10_000)
        exact = [s for s in all_sessions if s.id == ref_str]
        if len(exact) == 1:
            return exact[0].path
        prefix = [s for s in all_sessions if s.id.startswith(ref_str)]
        if len(prefix) == 1:
            return prefix[0].path
        if len(prefix) > 1:
            matches = ", ".join(s.id for s in prefix[:5])
            raise SessionError(
                f"Ambiguous session ID {ref_str!r}; matches: {matches}."
            )
        raise SessionError(f"Session not found: {ref_str!r}.")

    def load(self, ref: str | Path) -> LoadedSession:
        """Load a full session state from path, ID, or unique ID prefix."""
        path = self.resolve_path(ref)
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError as exc:
            raise SessionError(f"Failed to read session {path}: {exc}") from exc
        if not lines:
            raise SessionError(f"Session file is empty: {path}")

        try:
            header = json.loads(lines[0])
        except json.JSONDecodeError as exc:
            raise SessionError(f"Corrupt session header in {path}: {exc}") from exc
        if not isinstance(header, dict) or header.get("type") != "session":
            raise SessionError(f"Invalid session header in {path}.")

        session_id = str(header.get("id") or path.stem)
        cwd = str(header.get("cwd") or "")
        model = str(header.get("model") or "")
        system_prompt = str(header.get("system_prompt") or "")

        raw_messages: list[dict[str, Any]] = []
        raw_tool_meta: list[tuple[int, ToolReplayMeta]] = []
        raw_reasoning: list[tuple[int, str]] = []
        usage = TokenUsage()
        last_usage = TokenUsage()
        last_summary: str | None = None
        first_kept_index: int | None = None

        for line in lines[1:]:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, dict):
                continue
            rtype = rec.get("type")
            if rtype == "message":
                msg = rec.get("message")
                if isinstance(msg, dict) and msg.get("role"):
                    raw_idx = len(raw_messages)
                    raw_messages.append(msg)
                    raw_meta = rec.get("meta")
                    if isinstance(raw_meta, dict):
                        raw_tool_meta.append(
                            (raw_idx, ToolReplayMeta.from_dict(raw_meta))
                        )
                    raw_r = rec.get("reasoning")
                    if isinstance(raw_r, str) and raw_r:
                        raw_reasoning.append((raw_idx, raw_r))
            elif rtype == "compaction":
                summary_text = rec.get("summary")
                raw_idx_kept = rec.get("first_kept_index")
                if (
                    isinstance(summary_text, str)
                    and summary_text.strip()
                    and isinstance(raw_idx_kept, int)
                    and not isinstance(raw_idx_kept, bool)
                ):
                    last_summary = summary_text.strip()
                    first_kept_index = max(0, min(len(raw_messages), raw_idx_kept))
            elif rtype == "usage":
                usage = _usage_from_dict(rec.get("usage"))
                last_usage = _usage_from_dict(rec.get("last_usage"))

        # Project API context: [system] + [latest summary] + raw_messages[first_kept_index:]
        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        start_raw = 0
        if last_summary is not None and first_kept_index is not None:
            messages.append(format_compaction_message(last_summary))
            start_raw = first_kept_index
        msg_offset = len(messages)
        messages.extend(raw_messages[start_raw:])

        tool_meta: dict[str, deque[ToolReplayMeta]] = {}
        for raw_idx, meta in raw_tool_meta:
            if raw_idx >= start_raw:
                tool_meta.setdefault(meta.call_id, deque()).append(meta)

        reasoning_by_index: dict[int, str] = {}
        for raw_idx, r_text in raw_reasoning:
            if raw_idx >= start_raw:
                reasoning_by_index[msg_offset + (raw_idx - start_raw)] = r_text

        return LoadedSession(
            id=session_id,
            path=path,
            cwd=cwd,
            model=model,
            system_prompt=system_prompt,
            messages=messages,
            usage=usage,
            last_usage=last_usage,
            tool_meta=tool_meta,
            reasoning_by_index=reasoning_by_index,
            last_summary=last_summary,
            raw_message_count=len(raw_messages),
        )

    def latest(self, *, cwd: Path | None = None) -> LoadedSession | None:
        """Load the most recent session for cwd, or None if none exists."""
        recent = self.list_sessions(cwd=cwd, limit=1)
        if not recent:
            return None
        return self.load(recent[0].path)
