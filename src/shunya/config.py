"""Configuration and validation for shunya (~/.shunya/config.toml)."""

from __future__ import annotations

import math
import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SHUNYA_HOME = Path.home() / ".shunya"
CONFIG_PATH = SHUNYA_HOME / "config.toml"
THEMES_DIR = SHUNYA_HOME / "themes"
SESSIONS_DIR = SHUNYA_HOME / "sessions"

DEFAULT_BASE_URL = "https://api.sarvam.ai/v2"
DEFAULT_MODEL = "sarvam-105b"
DEFAULT_TIMEOUT = 120.0
DEFAULT_THEME = "shunya-dark"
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


@dataclass(frozen=True)
class LLMConfig:
    """Resolved runtime settings from ~/.shunya/config.toml, CLI flags, and SARVAM_API_KEY."""

    api_key: str = field(repr=False)
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    timeout: float = DEFAULT_TIMEOUT
    theme: str = DEFAULT_THEME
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
        resolved_window = _require_positive_int(
            data, "context_window", DEFAULT_CONTEXT_WINDOW, config_path
        )

        return cls(
            api_key=api_key,
            base_url=resolved_url,
            model=resolved_model,
            timeout=resolved_timeout,
            theme=resolved_theme,
            context_window=resolved_window,
        )
