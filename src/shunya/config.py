"""Configuration and validation for shunya (~/.shunya/config.toml)."""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SHUNYA_HOME = Path.home() / ".shunya"
CONFIG_PATH = SHUNYA_HOME / "config.toml"
THEMES_DIR = SHUNYA_HOME / "themes"
SESSIONS_DIR = SHUNYA_HOME / "sessions"
MODELS_CACHE_PATH = SHUNYA_HOME / "cache" / "models.json"
USER_MODELS_PATH = SHUNYA_HOME / "models.json"

DEFAULT_BASE_URL = "https://api.sarvam.ai/v2"
DEFAULT_MODEL = "sarvam-105b"
DEFAULT_TIMEOUT = 120.0
DEFAULT_THEME = "shunya-dark"
DEFAULT_LOGO = "orbit"
DEFAULT_REASONING_EFFORT_CHOICES: tuple[str, ...] = (
    "none",
    "low",
    "medium",
    "high",
    "max",
)
LOGO_MODE_CHOICES: tuple[str, ...] = (
    "orbit",
    "breath",
    "wave",
    "pendulum",
    "counter",
)
DEFAULT_CONTEXT_WINDOW = 128_000


class ConfigError(ValueError):
    """Raised when required configuration or credentials are missing or invalid."""


def _read_toml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"Failed to read {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"Invalid config in {path}: expected a TOML table.")
    return data


def _require_str(data: dict[str, Any], key: str, default: str, path: Path) -> str:
    if key not in data:
        return default
    val = data[key]
    if not isinstance(val, str) or not val.strip():
        raise ConfigError(f"Invalid '{key}' in {path}: expected a non-empty string.")
    return val.strip()


def _require_positive_float(
    data: dict[str, Any], key: str, default: float, path: Path
) -> float:
    if key not in data:
        return default
    val = data[key]
    if (
        isinstance(val, bool)
        or not isinstance(val, (int, float))
        or not math.isfinite(val)
        or val <= 0
    ):
        raise ConfigError(f"Invalid '{key}' in {path}: expected a finite number > 0.")
    return float(val)


def _require_positive_int(
    data: dict[str, Any], key: str, default: int, path: Path
) -> int:
    if key not in data:
        return default
    val = data[key]
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        raise ConfigError(f"Invalid '{key}' in {path}: expected an integer > 0.")
    return val


def save_config_value(
    key: str,
    value: str,
    *,
    config_path: Path = CONFIG_PATH,
) -> None:
    """Persist a top-level string key in config_path while preserving other content."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", key):
        raise ConfigError(f"Invalid config key: {key!r}.")

    existing = ""
    if config_path.is_file():
        try:
            existing = config_path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ConfigError(f"Failed to read {config_path}: {exc}") from exc

    assignment = f"{key} = {json.dumps(value)}"
    key_pattern = re.compile(rf"^\s*{re.escape(key)}\s*=")
    table_pattern = re.compile(r"^\s*\[")

    lines = existing.splitlines(keepends=True)
    split_idx = next(
        (idx for idx, line in enumerate(lines) if table_pattern.match(line)),
        len(lines),
    )
    top_lines = lines[:split_idx]
    rest_lines = lines[split_idx:]

    replaced = False
    for idx, line in enumerate(top_lines):
        if key_pattern.match(line):
            ending = "\n" if line.endswith("\n") else ""
            top_lines[idx] = f"{assignment}{ending}"
            replaced = True
            break

    if not replaced:
        if top_lines and not top_lines[-1].endswith("\n"):
            top_lines[-1] += "\n"
        if rest_lines and top_lines and top_lines[-1].strip():
            top_lines.append(f"{assignment}\n\n")
        else:
            top_lines.append(f"{assignment}\n")

    updated = "".join(top_lines) + "".join(rest_lines)
    try:
        tomllib.loads(updated)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"Refusing to write invalid TOML to {config_path}: {exc}") from exc

    config_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=config_path.parent, prefix=".config.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(updated)
        os.replace(tmp_path, config_path)
    except OSError as exc:
        tmp_path.unlink(missing_ok=True)
        raise ConfigError(f"Failed to write {config_path}: {exc}") from exc


def delete_config_key(
    key: str,
    *,
    config_path: Path = CONFIG_PATH,
) -> None:
    """Remove a top-level key from config_path if present, preserving other content."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", key):
        raise ConfigError(f"Invalid config key: {key!r}.")
    if not config_path.is_file():
        return
    try:
        existing = config_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"Failed to read {config_path}: {exc}") from exc

    key_pattern = re.compile(rf"^\s*{re.escape(key)}\s*=")
    table_pattern = re.compile(r"^\s*\[")
    lines = existing.splitlines(keepends=True)
    split_idx = next(
        (idx for idx, line in enumerate(lines) if table_pattern.match(line)),
        len(lines),
    )
    top_lines = [line for line in lines[:split_idx] if not key_pattern.match(line)]
    if len(top_lines) == split_idx:
        return
    updated = "".join(top_lines) + "".join(lines[split_idx:])
    try:
        tomllib.loads(updated)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"Refusing to write invalid TOML to {config_path}: {exc}") from exc

    fd, tmp_name = tempfile.mkstemp(dir=config_path.parent, prefix=".config.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(updated)
        os.replace(tmp_path, config_path)
    except OSError as exc:
        tmp_path.unlink(missing_ok=True)
        raise ConfigError(f"Failed to write {config_path}: {exc}") from exc


@dataclass(frozen=True)
class LLMConfig:
    """Resolved runtime settings from ~/.shunya/config.toml, CLI flags, and SARVAM_API_KEY."""

    api_key: str = field(repr=False)
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    timeout: float = DEFAULT_TIMEOUT
    theme: str = DEFAULT_THEME
    logo: str = DEFAULT_LOGO
    reasoning_effort: str | None = None
    context_window: int = DEFAULT_CONTEXT_WINDOW

    @classmethod
    def load(
        cls,
        *,
        model: str | None = None,
        config_path: Path = CONFIG_PATH,
    ) -> LLMConfig:
        """Load and validate configuration from config_path, CLI overrides, and env."""
        api_key = (os.getenv("SARVAM_API_KEY") or "").strip()
        if not api_key:
            raise ConfigError(
                "Missing SARVAM_API_KEY. Export it in your shell before running shunya."
            )

        data = _read_toml(config_path)

        resolved_url = _require_str(
            data, "base_url", DEFAULT_BASE_URL, config_path
        ).rstrip("/")
        if not resolved_url.startswith(("http://", "https://")):
            raise ConfigError(
                f"Invalid 'base_url' in {config_path}: {resolved_url!r}. "
                "Expected an http:// or https:// URL."
            )

        file_model = _require_str(data, "model", DEFAULT_MODEL, config_path)
        resolved_model = (model if model is not None else file_model).strip()
        if not resolved_model:
            raise ConfigError("Model name must not be empty.")

        resolved_timeout = _require_positive_float(
            data, "timeout", DEFAULT_TIMEOUT, config_path
        )
        resolved_theme = _require_str(data, "theme", DEFAULT_THEME, config_path)
        resolved_logo = _require_str(data, "logo", DEFAULT_LOGO, config_path).lower()
        if resolved_logo not in LOGO_MODE_CHOICES:
            valid = ", ".join(LOGO_MODE_CHOICES)
            raise ConfigError(
                f"Invalid 'logo' in {config_path}: {resolved_logo!r}. "
                f"Expected one of: {valid}."
            )
        resolved_reasoning: str | None = None
        if "reasoning_effort" in data:
            raw_reasoning = _require_str(
                data, "reasoning_effort", "", config_path
            ).lower()
            if raw_reasoning != "default":
                if raw_reasoning not in DEFAULT_REASONING_EFFORT_CHOICES:
                    valid = ", ".join(DEFAULT_REASONING_EFFORT_CHOICES)
                    raise ConfigError(
                        f"Invalid 'reasoning_effort' in {config_path}: "
                        f"{raw_reasoning!r}. Expected one of: {valid}."
                    )
                resolved_reasoning = raw_reasoning

        if "context_window" in data:
            resolved_window = _require_positive_int(
                data, "context_window", DEFAULT_CONTEXT_WINDOW, config_path
            )
        else:
            from shunya.core.models import lookup_context_window

            resolved_window = lookup_context_window(resolved_model) or DEFAULT_CONTEXT_WINDOW

        return cls(
            api_key=api_key,
            base_url=resolved_url,
            model=resolved_model,
            timeout=resolved_timeout,
            theme=resolved_theme,
            logo=resolved_logo,
            reasoning_effort=resolved_reasoning,
            context_window=resolved_window,
        )
