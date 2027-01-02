"""Shared slash command registry, parser, and formatters."""

from __future__ import annotations

import math
import shlex
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from shunya.config import (
    ConfigError,
    DEFAULT_CONTEXT_WINDOW,
    DEFAULT_REASONING_EFFORT_CHOICES,
    delete_config_key,
    save_config_value,
)
from shunya.core.models import (
    ModelCatalog,
    ModelInfo,
    load_model_catalog,
    lookup_context_window,
    resolve_reasoning_effort,
    save_model_cache,
    touch_model_cache,
)
from shunya.core.permissions import PermissionMode

if TYPE_CHECKING:
    from shunya.core.agent import AgentSession
    from shunya.core.client import TokenUsage
    from shunya.core.sessions import LoadedSession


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


def _parse_rate(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    rate = float(value)
    if not math.isfinite(rate) or rate < 0:
        return None
    return rate


def cache_hit_pct(usage: TokenUsage) -> int:
    """Return rounded cached-prompt hit percentage (0..100)."""
    if usage.cached_tokens <= 0 or usage.prompt_tokens <= 0:
        return 0
    return int(round(min(1.0, usage.cached_tokens / usage.prompt_tokens) * 100))


def estimate_usage_cost(
    usage: TokenUsage,
    pricing: dict[str, Any] | None,
) -> tuple[str, float, float] | None:
    """Return ``(currency, cost, cache_savings)`` using per-1M-token rates, or None."""
    if not isinstance(pricing, dict):
        return None
    in_rate = _parse_rate(pricing.get("input"))
    out_rate = _parse_rate(pricing.get("output"))
    if in_rate is None or out_rate is None:
        return None
    cached_rate = _parse_rate(pricing.get("cached_input"))
    if cached_rate is None:
        cached_rate = in_rate
    cached = min(max(0, usage.cached_tokens), max(0, usage.prompt_tokens))
    uncached = max(0, usage.prompt_tokens - cached)
    cost = (uncached * in_rate + cached * cached_rate + usage.completion_tokens * out_rate) / 1_000_000
    savings = (cached * max(0.0, in_rate - cached_rate)) / 1_000_000
    raw_currency = pricing.get("currency")
    currency = raw_currency.strip() if isinstance(raw_currency, str) else ""
    if not currency:
        return None
    return currency, cost, savings


def _fmt_cached_suffix(usage: TokenUsage) -> str:
    if usage.cached_tokens <= 0 or usage.prompt_tokens <= 0:
        return ""
    return f" / cached {usage.cached_tokens:,} ({cache_hit_pct(usage)}%)"


def format_usage(
    session: AgentSession,
    context_window: int,
    *,
    pricing: dict[str, Any] | None = None,
) -> str:
    """Format cumulative, last-turn, cache hit, cost, and context-window stats."""
    ctx_used = session.last_usage.prompt_tokens + session.last_usage.completion_tokens
    pct = int(round(min(1.0, ctx_used / context_window) * 100)) if context_window > 0 else 0
    last = session.last_turn_usage
    total = session.usage
    lines = [
        f"Model:        {session.model}",
        f"Context:      {ctx_used:,} / {context_window:,} ({pct}%)",
        (
            f"Last turn:    {last.total_tokens:,} tok "
            f"(in {last.prompt_tokens:,} / "
            f"out {last.completion_tokens:,}{_fmt_cached_suffix(last)})"
        ),
        (
            f"Session:      {total.total_tokens:,} tok "
            f"(in {total.prompt_tokens:,} / "
            f"out {total.completion_tokens:,}{_fmt_cached_suffix(total)})"
        ),
    ]
    est = estimate_usage_cost(total, pricing) if total.total_tokens > 0 else None
    if est is not None:
        currency, cost, savings = est
        saved_note = f" (saved {currency} {savings:.4f})" if savings > 0 else ""
        lines.append(f"Est. cost:    {currency} {cost:.4f}{saved_note} (@ current model rate)")
    if session.store is not None and session.store.session_id:
        lines.append(f"Session ID:   {session.store.session_id}")
    return "\n".join(lines)


@dataclass(frozen=True)
class ModelSwitchResult:
    """Outcome of switching the active model on a session."""

    context_window: int
    switched: bool
    warning: str | None = None


@dataclass(frozen=True)
class ModelRefreshResult:
    """Outcome of refreshing the model catalog from /models."""

    status: Literal["unchanged", "empty", "updated"]
    catalog: ModelCatalog | None = None
    touched_at: float | None = None
    warning: str | None = None


@dataclass(frozen=True)
class ThinkingUpdateResult:
    """Outcome of applying a /thinking effort change."""

    status: Literal["default", "set", "unsupported", "invalid"]
    level: str | None = None
    display_name: str = ""
    allowed: tuple[str, ...] = ()
    warning: str | None = None


def _models_by_id(
    models: list[ModelInfo] | dict[str, ModelInfo] | None,
) -> dict[str, ModelInfo]:
    if models is None:
        return {m.id: m for m in load_model_catalog().models}
    if isinstance(models, dict):
        return models
    return {m.id: m for m in models}


def resolve_context_window(
    model_id: str,
    models: list[ModelInfo] | dict[str, ModelInfo] | None = None,
) -> int:
    """Return the configured context window for model_id, falling back to default."""
    return lookup_context_window(model_id, models) or DEFAULT_CONTEXT_WINDOW


def allowed_thinking_choices(
    model_id: str,
    models: list[ModelInfo] | dict[str, ModelInfo] | None = None,
) -> tuple[str, ...]:
    """Return selectable reasoning_effort values for model_id."""
    info = _models_by_id(models).get(model_id)
    if info is None:
        return DEFAULT_REASONING_EFFORT_CHOICES
    if not info.supports_reasoning:
        return ()
    return info.reasoning_efforts


def switch_model(
    session: AgentSession,
    new_model: str,
    models: list[ModelInfo] | dict[str, ModelInfo] | None = None,
) -> ModelSwitchResult:
    """Update session.model and context window, resetting reasoning effort on switch."""
    switched = new_model != session.model
    session.model = new_model
    context_window = resolve_context_window(new_model, models)
    session.context_window = context_window
    warning: str | None = None
    if switched:
        session.reasoning_effort = None
        try:
            delete_config_key("reasoning_effort")
        except ConfigError as exc:
            warning = str(exc)
    return ModelSwitchResult(
        context_window=context_window,
        switched=switched,
        warning=warning,
    )


async def refresh_model_catalog(
    session: AgentSession,
    *,
    etag: str | None = None,
) -> ModelRefreshResult:
    """Fetch /models with ETag support, persist cache, and sync session context window."""
    fetched, new_etag = await session.client.list_models(etag=etag)
    if fetched is None:
        touched_at: float | None = None
        try:
            touched_at = touch_model_cache(etag=new_etag or etag)
        except OSError:
            pass
        return ModelRefreshResult(status="unchanged", touched_at=touched_at)

    if not fetched:
        return ModelRefreshResult(status="empty")

    warning: str | None = None
    try:
        save_model_cache(fetched, etag=new_etag)
    except OSError as exc:
        warning = str(exc)

    catalog = load_model_catalog()
    info = _models_by_id(catalog.models).get(session.model)
    if info is not None and info.context_length:
        session.context_window = info.context_length
    return ModelRefreshResult(status="updated", catalog=catalog, warning=warning)


def apply_thinking_level(
    session: AgentSession,
    raw_level: str,
    models: list[ModelInfo] | dict[str, ModelInfo] | None = None,
) -> ThinkingUpdateResult:
    """Validate and persist a /thinking effort selection on session."""
    level = raw_level.strip().lower()
    if level == "default":
        session.reasoning_effort = None
        warning: str | None = None
        try:
            delete_config_key("reasoning_effort")
        except ConfigError as exc:
            warning = str(exc)
        return ThinkingUpdateResult(status="default", warning=warning)

    table = _models_by_id(models)
    info = table.get(session.model)
    allowed = allowed_thinking_choices(session.model, table)
    if not allowed:
        display_name = (
            info.display_name if info is not None and info.display_name else session.model
        )
        return ThinkingUpdateResult(status="unsupported", display_name=display_name)
    if level not in allowed:
        return ThinkingUpdateResult(status="invalid", level=level, allowed=allowed)

    session.reasoning_effort = level
    warning = None
    try:
        save_config_value("reasoning_effort", level)
    except ConfigError as exc:
        warning = str(exc)
    return ThinkingUpdateResult(status="set", level=level, warning=warning)


def resume_loaded_session(
    loaded: LoadedSession,
    session: AgentSession,
    models: list[ModelInfo] | dict[str, ModelInfo] | None = None,
) -> tuple[AgentSession, int]:
    """Rebuild an AgentSession from loaded using current runtime settings."""
    from shunya.core.agent import AgentSession as AgentSessionCls

    table = _models_by_id(models)
    resumed_model = loaded.model or session.model
    info = table.get(resumed_model)
    context_window = resolve_context_window(resumed_model, table)
    resumed = AgentSessionCls.from_loaded(
        loaded,
        client=session.client,
        model=resumed_model,
        cwd=session.cwd,
        tools_enabled=session.tools_enabled,
        permissions=session.permissions,
        max_turns=session.max_turns,
        store=session.store,
        context_window=context_window,
        reasoning_effort=resolve_reasoning_effort(info, session.reasoning_effort),
    )
    return resumed, context_window
