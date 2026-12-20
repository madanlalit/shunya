"""Configuration and validation for shunya."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

DEFAULT_BASE_URL = "https://api.sarvam.ai/v2"
DEFAULT_MODEL = "sarvam-105b"
DEFAULT_TIMEOUT = 120.0


class ConfigError(ValueError):
    """Raised when required configuration or credentials are missing or invalid."""


@dataclass(frozen=True)
class LLMConfig:
    """Resolved runtime settings for talking to Sarvam AI."""

    api_key: str = field(repr=False)
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    timeout: float = DEFAULT_TIMEOUT

    @classmethod
    def from_env(cls, model: str | None = None) -> LLMConfig:
        """Load and validate configuration from explicit overrides and env vars."""
        api_key = (os.getenv("SARVAM_API_KEY") or "").strip()
        if not api_key:
            raise ConfigError(
                "Missing SARVAM_API_KEY. Export it in your shell before running shunya."
            )

        resolved_url = (
            (os.getenv("SHUNYA_BASE_URL") or DEFAULT_BASE_URL).strip().rstrip("/")
        )
        if not resolved_url.startswith(("http://", "https://")):
            raise ConfigError(
                f"Invalid SHUNYA_BASE_URL: {resolved_url!r}. "
                "Expected an http:// or https:// URL."
            )

        resolved_model = (model or os.getenv("SHUNYA_MODEL") or DEFAULT_MODEL).strip()
        if not resolved_model:
            raise ConfigError("SHUNYA_MODEL must not be empty.")

        raw_timeout = (os.getenv("SHUNYA_TIMEOUT") or "").strip()
        if raw_timeout:
            try:
                resolved_timeout = float(raw_timeout)
            except ValueError as exc:
                raise ConfigError(
                    f"Invalid SHUNYA_TIMEOUT: {raw_timeout!r}. Expected a number of seconds."
                ) from exc
            if resolved_timeout <= 0:
                raise ConfigError("SHUNYA_TIMEOUT must be greater than zero.")
        else:
            resolved_timeout = DEFAULT_TIMEOUT

        return cls(
            api_key=api_key,
            base_url=resolved_url,
            model=resolved_model,
            timeout=resolved_timeout,
        )
