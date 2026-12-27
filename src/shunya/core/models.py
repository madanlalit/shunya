"""Model catalog loading, API normalization, caching, and user overrides."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from shunya.config import MODELS_CACHE_PATH, USER_MODELS_PATH

BUNDLED_MODELS_PATH = Path(__file__).resolve().parents[1] / "models.json"
DEFAULT_MODELS_TTL_SECONDS = 24 * 60 * 60


@dataclass(frozen=True)
class ModelInfo:
    """Metadata for a single chat-completion model."""

    id: str
    display_name: str = ""
    context_length: int | None = None
    supports_tools: bool = True
    access: str = "standard"
    status: str = "ga"
    reasoning: dict[str, Any] | None = None
    pricing: dict[str, Any] | None = None

    @property
    def supports_reasoning(self) -> bool:
        return isinstance(self.reasoning, dict)

    @property
    def reasoning_efforts(self) -> tuple[str, ...]:
        if not isinstance(self.reasoning, dict):
            return ()
        efforts = self.reasoning.get("efforts")
        if not isinstance(efforts, list):
            return ()
        return tuple(
            e.strip().lower() for e in efforts if isinstance(e, str) and e.strip()
        )

    @property
    def default_reasoning_effort(self) -> str | None:
        if not isinstance(self.reasoning, dict):
            return None
        val = self.reasoning.get("default_effort")
        return val.strip().lower() if isinstance(val, str) and val.strip() else None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "id": self.id,
            "display_name": self.display_name or self.id,
            "context_length": self.context_length,
            "supports_tools": self.supports_tools,
            "access": self.access,
            "status": self.status,
        }
        if self.reasoning is not None:
            data["reasoning"] = self.reasoning
        if self.pricing is not None:
            data["pricing"] = self.pricing
        return data


@dataclass(frozen=True)
class ModelCatalog:
    """Merged model list together with cache freshness metadata."""

    models: list[ModelInfo]
    fetched_at: float | None = None
    etag: str | None = None


def _parse_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return value


def _parse_timestamp(raw: Any) -> float | None:
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return float(raw)
    if isinstance(raw, str) and raw.strip():
        text = raw.strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(text)
        except ValueError:
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    return None


def _sort_models(models: list[ModelInfo]) -> list[ModelInfo]:
    def key(m: ModelInfo) -> tuple[int, int, str]:
        prov = 0 if m.access == "standard" else 1
        rank = 0 if m.id == "sarvam-105b" else (1 if m.id.startswith("sarvam-") else 2)
        return (prov, rank, m.id)

    return sorted(models, key=key)


def _extract_reasoning(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    subset = {
        k: raw[k]
        for k in ("default_on", "can_disable", "efforts", "default_effort")
        if k in raw
    }
    return subset or None


def _extract_pricing(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    subset = {
        k: raw[k]
        for k in ("currency", "input", "cached_input", "output")
        if k in raw
    }
    return subset or None


def _parse_model_entry(
    raw: Any,
    *,
    include_provisioned: bool = False,
) -> ModelInfo | None:
    if not isinstance(raw, dict):
        return None
    model_id = raw.get("id")
    if not isinstance(model_id, str) or not model_id.strip():
        return None
    model_id = model_id.strip()

    # Filter out non-chat models when the server advertises type/endpoints.
    model_type = raw.get("type")
    if isinstance(model_type, str) and model_type and model_type != "chat":
        return None
    endpoints = raw.get("endpoints")
    if isinstance(endpoints, list) and endpoints:
        if not any(
            isinstance(ep, str) and ep.endswith("/chat/completions") for ep in endpoints
        ):
            return None

    access_raw = raw.get("access")
    access = access_raw.strip() if isinstance(access_raw, str) and access_raw.strip() else "standard"
    if not include_provisioned and access != "standard":
        return None

    display_name = raw.get("display_name")
    status = raw.get("status")
    supports_tools = raw.get("supports_tools")
    return ModelInfo(
        id=model_id,
        display_name=(
            display_name.strip()
            if isinstance(display_name, str) and display_name.strip()
            else model_id
        ),
        context_length=_parse_int(raw.get("context_length")),
        supports_tools=bool(supports_tools) if isinstance(supports_tools, bool) else True,
        access=access,
        status=status.strip() if isinstance(status, str) and status.strip() else "ga",
        reasoning=_extract_reasoning(raw.get("reasoning")),
        pricing=_extract_pricing(raw.get("pricing")),
    )


def _merge_model(base: ModelInfo, override: dict[str, Any]) -> ModelInfo:
    display_name = override.get("display_name")
    ctx = override.get("context_length")
    tools = override.get("supports_tools")
    access = override.get("access")
    status = override.get("status")
    reasoning = (
        _extract_reasoning(override.get("reasoning"))
        if "reasoning" in override
        else base.reasoning
    )
    pricing = (
        _extract_pricing(override.get("pricing"))
        if "pricing" in override
        else base.pricing
    )
    return ModelInfo(
        id=base.id,
        display_name=(
            display_name.strip()
            if isinstance(display_name, str) and display_name.strip()
            else base.display_name
        ),
        context_length=(
            _parse_int(ctx) if "context_length" in override else base.context_length
        ),
        supports_tools=tools if isinstance(tools, bool) else base.supports_tools,
        access=access.strip() if isinstance(access, str) and access.strip() else base.access,
        status=status.strip() if isinstance(status, str) and status.strip() else base.status,
        reasoning=reasoning,
        pricing=pricing,
    )


def normalize_api_models(
    payload: Any,
    *,
    include_provisioned: bool = False,
) -> list[ModelInfo]:
    """Normalize an OpenAI/Sarvam /models JSON payload into serverless chat models."""
    if isinstance(payload, dict):
        items = payload.get("data")
        if not isinstance(items, list):
            items = payload.get("models")
    elif isinstance(payload, list):
        items = payload
    else:
        items = None
    if not isinstance(items, list):
        return []

    seen: dict[str, ModelInfo] = {}
    for raw in items:
        info = _parse_model_entry(raw, include_provisioned=include_provisioned)
        if info is not None:
            seen[info.id] = info
    return _sort_models(list(seen.values()))


def _read_models_file(
    path: Path,
) -> tuple[list[dict[str, Any]], float | None, str | None] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

    fetched_at: float | None = None
    etag: str | None = None
    if isinstance(data, dict):
        fetched_at = _parse_timestamp(data.get("fetched_at"))
        raw_etag = data.get("etag")
        if isinstance(raw_etag, str) and raw_etag.strip():
            etag = raw_etag.strip()
        items = data.get("models")
        if not isinstance(items, list):
            items = data.get("data")
    elif isinstance(data, list):
        items = data
    else:
        return None

    if not isinstance(items, list):
        return None
    return [item for item in items if isinstance(item, dict)], fetched_at, etag


def load_model_catalog(
    *,
    bundled_path: Path = BUNDLED_MODELS_PATH,
    cache_path: Path = MODELS_CACHE_PATH,
    user_path: Path = USER_MODELS_PATH,
) -> ModelCatalog:
    """Load chat models from bundled snapshot, overridden by cache and user models.json."""
    by_id: dict[str, ModelInfo] = {}
    fetched_at: float | None = None
    etag: str | None = None

    bundled = _read_models_file(bundled_path)
    if bundled is not None:
        for raw in bundled[0]:
            info = _parse_model_entry(raw)
            if info is not None:
                by_id[info.id] = info

    cached = _read_models_file(cache_path)
    if cached is not None:
        cache_models = [
            info for raw in cached[0] if (info := _parse_model_entry(raw)) is not None
        ]
        if cache_models:
            by_id = {m.id: m for m in cache_models}
            fetched_at = cached[1]
            etag = cached[2]

    # User overrides in ~/.shunya/models.json may opt into provisioned or custom models.
    user_data = _read_models_file(user_path)
    if user_data is not None:
        for raw in user_data[0]:
            raw_id = raw.get("id")
            if not isinstance(raw_id, str) or not raw_id.strip():
                continue
            model_id = raw_id.strip()
            if model_id in by_id:
                by_id[model_id] = _merge_model(by_id[model_id], raw)
            else:
                info = _parse_model_entry(raw, include_provisioned=True)
                if info is not None:
                    by_id[info.id] = info

    return ModelCatalog(
        models=_sort_models(list(by_id.values())),
        fetched_at=fetched_at,
        etag=etag,
    )


def is_cache_stale(
    fetched_at: float | None,
    *,
    ttl_seconds: float = DEFAULT_MODELS_TTL_SECONDS,
    now: float | None = None,
) -> bool:
    """Return True if cache has never been fetched or is older than ttl_seconds."""
    if fetched_at is None:
        return True
    current = datetime.now(timezone.utc).timestamp() if now is None else now
    return (current - fetched_at) >= ttl_seconds


def touch_model_cache(
    *,
    etag: str | None = None,
    cache_path: Path = MODELS_CACHE_PATH,
) -> float | None:
    """Update fetched_at (and optional ETag) in the existing cache file without altering models."""
    existing = _read_models_file(cache_path)
    if existing is None:
        return None
    raw_items, _, existing_etag = existing
    now_dt = datetime.now(timezone.utc)
    payload: dict[str, Any] = {
        "fetched_at": now_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    resolved_etag = etag or existing_etag
    if resolved_etag:
        payload["etag"] = resolved_etag
    payload["models"] = raw_items

    encoded = json.dumps(payload, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(dir=cache_path.parent, prefix=".models.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(encoded)
        os.replace(tmp_path, cache_path)
    except OSError:
        tmp_path.unlink(missing_ok=True)
        raise
    return now_dt.timestamp()


def save_model_cache(
    models: list[ModelInfo],
    *,
    etag: str | None = None,
    cache_path: Path = MODELS_CACHE_PATH,
) -> float:
    """Atomically write normalized models (and optional ETag) to the cache file."""
    now_dt = datetime.now(timezone.utc)
    payload: dict[str, Any] = {
        "fetched_at": now_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    if etag:
        payload["etag"] = etag
    payload["models"] = [m.to_dict() for m in models]

    encoded = json.dumps(payload, indent=2) + "\n"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=cache_path.parent, prefix=".models.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(encoded)
        os.replace(tmp_path, cache_path)
    except OSError:
        tmp_path.unlink(missing_ok=True)
        raise
    return now_dt.timestamp()


def resolve_reasoning_effort(
    info: ModelInfo | None,
    requested: str | None,
) -> str | None:
    """Clamp requested reasoning_effort to what info supports (None = model default)."""
    if requested is None:
        return None
    level = requested.strip().lower()
    if not level or level == "default":
        return None
    if info is None:
        return level
    if not info.supports_reasoning:
        return None
    if level in info.reasoning_efforts:
        return level
    return None


def lookup_context_window(
    model_id: str,
    models: list[ModelInfo] | dict[str, ModelInfo] | None = None,
) -> int | None:
    """Look up a model's context window from the provided catalog or local files."""
    if models is None:
        table = {m.id: m for m in load_model_catalog().models}
    elif isinstance(models, dict):
        table = models
    else:
        table = {m.id: m for m in models}
    info = table.get(model_id)
    return info.context_length if info is not None else None
