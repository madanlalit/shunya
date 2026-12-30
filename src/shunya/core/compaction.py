"""Context compaction mirroring pi-coding-agent's summarization pipeline."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from shunya.core.client import LLMClient, TokenUsage

DEFAULT_RESERVE_TOKENS = 16_384
DEFAULT_KEEP_RECENT_TOKENS = 20_000
MAX_SERIALIZED_TOOL_OUTPUT = 2_000

SUMMARIZATION_SYSTEM_PROMPT = (
    "You are a context summarization assistant. Your task is to read a coding "
    "conversation and produce a structured summary so another LLM can seamlessly "
    "resume the work. Do NOT continue the conversation, do NOT answer questions "
    "inside the conversation, and do NOT invoke any tools. Output ONLY the "
    "structured summary using the exact markdown headings requested."
)

SUMMARIZATION_PROMPT = """The messages above are a conversation to summarize. Create a structured context checkpoint summary that another LLM will use to continue the work.

Use this EXACT format:

## Goal
[What the user is trying to accomplish]

## Constraints & Preferences
- [Any constraints, preferences, or requirements mentioned by the user]
- [(none) if none were mentioned]

## Progress
### Done
- [x] [Completed tasks/changes]

### In Progress
- [ ] [Current work]

### Blocked
- [Issues preventing progress, or (none)]

## Key Decisions
- **[Decision]**: [Brief rationale]

## Next Steps
1. [Ordered list of what should happen next]

## Critical Context
- [Exact file paths, function names, errors, commands, or facts needed to continue]

Keep each section concise and factual. Preserve exact file paths, error messages, and user instructions verbatim."""

UPDATE_SUMMARIZATION_PROMPT = """The messages above are NEW conversation messages to incorporate into the existing summary provided in <previous-summary> tags.

Update the existing structured summary with the new information. RULES:
- PRESERVE all still-relevant information from the previous summary.
- ADD new progress, decisions, and context from the new messages.
- UPDATE the Progress section (move items from In Progress to Done when completed).
- UPDATE Next Steps based on what was accomplished.
- REMOVE information only when it is clearly obsolete or superseded.
- Preserve exact file paths, error messages, and user instructions verbatim.

Use the exact same headings:
## Goal
## Constraints & Preferences
## Progress (### Done, ### In Progress, ### Blocked)
## Key Decisions
## Next Steps
## Critical Context"""


@dataclass(frozen=True)
class CompactionResult:
    """Summary and stats produced by a completed compaction."""

    summary: str
    tokens_before: int
    tokens_after: int
    summarized_count: int
    kept_count: int


def estimate_message_tokens(msg: dict[str, Any]) -> int:
    """Estimate token count for a single OpenAI-format message (chars / 4)."""
    chars = 16  # role/envelope overhead
    content = msg.get("content")
    if isinstance(content, str):
        chars += len(content)
    for tc in msg.get("tool_calls") or []:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        chars += len(str(fn.get("name") or ""))
        chars += len(str(fn.get("arguments") or ""))
    return max(1, math.ceil(chars / 4))


def estimate_messages_tokens(messages: list[dict[str, Any]]) -> int:
    """Estimate total tokens across a message list."""
    return sum(estimate_message_tokens(m) for m in messages)


def should_compact(
    context_tokens: int,
    context_window: int,
    reserve_tokens: int = DEFAULT_RESERVE_TOKENS,
) -> bool:
    """Return True when contextTokens > contextWindow - reserveTokens."""
    if context_window <= 0 or context_tokens <= 0:
        return False
    return context_tokens > max(0, context_window - reserve_tokens)


def _is_valid_cut_boundary(msg: dict[str, Any]) -> bool:
    """Never cut inside an assistant.tool_calls -> tool result sequence."""
    role = msg.get("role")
    if role == "user":
        return True
    if role == "assistant" and not msg.get("tool_calls"):
        return True
    return False


def find_cut_point(
    messages: list[dict[str, Any]],
    keep_recent_tokens: int = DEFAULT_KEEP_RECENT_TOKENS,
) -> int | None:
    """Walk backward keeping keep_recent_tokens verbatim without splitting tool pairs.

    Returns the index of the first kept message (> 0), or None if there is
    nothing safe to compact.
    """
    if len(messages) < 2:
        return None

    accumulated = 0
    cut_index: int | None = None

    for idx in range(len(messages) - 1, -1, -1):
        accumulated += estimate_message_tokens(messages[idx])
        if accumulated >= keep_recent_tokens:
            if _is_valid_cut_boundary(messages[idx]):
                cut_index = idx
                break
            # Keep walking backward to the start of the enclosing turn/tool group.
            for back in range(idx - 1, -1, -1):
                if _is_valid_cut_boundary(messages[back]):
                    cut_index = back
                    break
            break

    if cut_index is None or cut_index <= 0:
        return None
    return cut_index


def find_manual_cut_point(
    messages: list[dict[str, Any]],
    keep_recent_tokens: int = DEFAULT_KEEP_RECENT_TOKENS,
) -> int | None:
    """Find a cut point for manual /compact, falling back to last boundary if short."""
    cut = find_cut_point(messages, keep_recent_tokens=keep_recent_tokens)
    if cut is not None:
        return cut
    # On shorter sessions, keep the most recent user turn (or last safe boundary).
    for idx in range(len(messages) - 1, 0, -1):
        if messages[idx].get("role") == "user":
            return idx
    for idx in range(len(messages) - 1, 0, -1):
        if _is_valid_cut_boundary(messages[idx]):
            return idx
    return None


def _truncate_for_summary(text: str, limit: int = MAX_SERIALIZED_TOOL_OUTPUT) -> str:
    if len(text) <= limit:
        return text
    dropped = len(text) - limit
    head = int(limit * 0.6)
    tail = limit - head
    return f"{text[:head]}\n... [truncated {dropped} chars] ...\n{text[-tail:]}"


def _describe_tool_call(tc: dict[str, Any]) -> str:
    fn = tc.get("function") or {}
    name = str(fn.get("name") or "tool")
    raw_args = fn.get("arguments")
    if isinstance(raw_args, str) and raw_args.strip():
        try:
            parsed = json.loads(raw_args)
            if isinstance(parsed, dict) and isinstance(parsed.get("command"), str):
                return f"{name}({parsed['command']})"
        except json.JSONDecodeError:
            pass
        return f"{name}({_truncate_for_summary(raw_args, 300)})"
    return f"{name}()"


def serialize_messages(messages: list[dict[str, Any]]) -> str:
    """Serialize messages as plain text inside <conversation> tags."""
    lines: list[str] = []
    for msg in messages:
        role = msg.get("role")
        content = msg.get("content")
        if role == "user":
            if isinstance(content, str) and content.strip():
                lines.append(f"[User]: {content}")
        elif role == "assistant":
            if isinstance(content, str) and content.strip():
                lines.append(f"[Assistant]: {content}")
            for tc in msg.get("tool_calls") or []:
                if isinstance(tc, dict):
                    lines.append(f"[Assistant tool call]: {_describe_tool_call(tc)}")
        elif role == "tool":
            text = content if isinstance(content, str) else ""
            lines.append(f"[Tool result]: {_truncate_for_summary(text)}")
    return "<conversation>\n" + "\n\n".join(lines) + "\n</conversation>"


COMPACTION_PREFIX = (
    "The conversation history before this point was compacted into the "
    "following summary:\n\n"
    "<summary>\n"
)
COMPACTION_SUFFIX = "\n</summary>"


def format_compaction_message(summary: str) -> dict[str, Any]:
    """Wrap a compaction summary as a user message matching pi's <summary> tag."""
    return {
        "role": "user",
        "content": f"{COMPACTION_PREFIX}{summary.strip()}{COMPACTION_SUFFIX}",
    }


def extract_compaction_summary(msg: dict[str, Any]) -> str | None:
    """Extract inner summary text from a format_compaction_message dict, if matching."""
    if msg.get("role") != "user":
        return None
    content = msg.get("content")
    if not isinstance(content, str):
        return None
    if not content.startswith(COMPACTION_PREFIX) or not content.endswith(COMPACTION_SUFFIX):
        return None
    return content[len(COMPACTION_PREFIX) : -len(COMPACTION_SUFFIX)].strip()


async def summarize_messages(
    client: LLMClient,
    model: str,
    messages: list[dict[str, Any]],
    *,
    previous_summary: str | None = None,
    custom_instructions: str | None = None,
    on_retry: Callable[[int, int, float, str], None] | None = None,
) -> tuple[str, TokenUsage]:
    """Generate a standalone, tool-free structured summary of older messages."""
    serialized = serialize_messages(messages)
    parts: list[str] = [serialized]
    if previous_summary:
        parts.append(f"<previous-summary>\n{previous_summary.strip()}\n</previous-summary>")
        parts.append(UPDATE_SUMMARIZATION_PROMPT)
    else:
        parts.append(SUMMARIZATION_PROMPT)
    if custom_instructions and custom_instructions.strip():
        parts.append(f"Additional focus instructions:\n{custom_instructions.strip()}")

    reply = await client.chat(
        messages=[
            {"role": "system", "content": SUMMARIZATION_SYSTEM_PROMPT},
            {"role": "user", "content": "\n\n".join(parts)},
        ],
        model=model,
        on_retry=on_retry,
    )
    summary = reply.content.strip()
    if not summary:
        raise RuntimeError("Summarization model returned an empty summary.")
    return summary, reply.usage
