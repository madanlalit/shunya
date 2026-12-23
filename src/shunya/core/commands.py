"""Shared slash command registry, parser, and formatters."""

from __future__ import annotations

import shlex
from dataclasses import dataclass
from typing import TYPE_CHECKING

from shunya.core.permissions import PermissionMode

if TYPE_CHECKING:
    from shunya.core.agent import AgentSession


@dataclass(frozen=True)
class CommandSpec:
    """Metadata for a single slash command."""

    name: str
    description: str
    usage: str = ""
    aliases: tuple[str, ...] = ()
    takes_args: bool = False


COMMANDS: tuple[CommandSpec, ...] = (
    CommandSpec(
        name="new",
        description="Clear transcript and start a fresh session",
        aliases=("clear",),
    ),
    CommandSpec(
        name="resume",
        description="List or resume a saved session",
        usage="[id]",
        takes_args=True,
    ),
    CommandSpec(
        name="model",
        description="Show, switch, or refresh the active model",
        usage="[name|refresh]",
        takes_args=True,
    ),
    CommandSpec(
        name="thinking",
        description="Select thinking / reasoning effort",
        usage="[level|default]",
        aliases=("think", "reasoning"),
        takes_args=True,
    ),
    CommandSpec(
        name="usage",
        description="Show token usage and context window %",
    ),
    CommandSpec(
        name="compact",
        description="Summarize older history to free context",
        usage="[instructions]",
        takes_args=True,
    ),
    CommandSpec(
        name="settings",
        description="Configure permissions, theme, and logo",
        takes_args=True,
    ),
    CommandSpec(
        name="exit",
        description="Quit shunya",
        aliases=("quit",),
    ),
)

_ALIAS_MAP: dict[str, CommandSpec] = {}
for _spec in COMMANDS:
    _ALIAS_MAP[_spec.name] = _spec
    for _alias in _spec.aliases:
        _ALIAS_MAP[_alias] = _spec


def resolve_command(name: str) -> CommandSpec | None:
    """Look up a command spec by canonical name or alias."""
    return _ALIAS_MAP.get(name.lower())


def match_commands(prefix: str) -> list[CommandSpec]:
    """Return commands whose name or alias starts with prefix (case-insensitive)."""
    needle = prefix.strip().lower()
    if not needle:
        return list(COMMANDS)
    matches: list[CommandSpec] = []
    for spec in COMMANDS:
        if spec.name.startswith(needle) or any(
            alias.startswith(needle) for alias in spec.aliases
        ):
            matches.append(spec)
    return matches


def parse_slash_command(text: str) -> tuple[str, list[str]] | None:
    """Parse '/cmd arg1 arg2', returning (name, args) or None if not a slash command."""
    stripped = text.strip()
    if not stripped.startswith("/"):
        return None
    body = stripped[1:].strip()
    if not body:
        return None
    try:
        tokens = shlex.split(body)
    except ValueError:
        tokens = body.split()
    if not tokens:
        return None
    raw_name = tokens[0].lower()
    spec = resolve_command(raw_name)
    return (spec.name if spec is not None else raw_name), tokens[1:]


def parse_permission_mode(raw: str) -> PermissionMode | None:
    """Parse an interactive bash permission mode ('ask' or 'auto')."""
    value = raw.strip().lower()
    if value == "ask":
        return "ask"
    if value == "auto":
        return "auto"
    return None


def format_usage(session: AgentSession, context_window: int) -> str:
    """Format cumulative, last-turn, and context-window token stats."""
    ctx_used = session.last_usage.prompt_tokens + session.last_usage.completion_tokens
    pct = int(round(min(1.0, ctx_used / context_window) * 100)) if context_window > 0 else 0
    lines = [
        f"Model:        {session.model}",
        f"Context:      {ctx_used:,} / {context_window:,} ({pct}%)",
        (
            f"Last turn:    {session.last_turn_usage.total_tokens:,} tok "
            f"(in {session.last_turn_usage.prompt_tokens:,} / "
            f"out {session.last_turn_usage.completion_tokens:,})"
        ),
        (
            f"Session:      {session.usage.total_tokens:,} tok "
            f"(in {session.usage.prompt_tokens:,} / "
            f"out {session.usage.completion_tokens:,})"
        ),
    ]
    if session.store is not None and session.store.session_id:
        lines.append(f"Session ID:   {session.store.session_id}")
    return "\n".join(lines)
