"""Configuration and validation for shunya."""

from __future__ import annotations

import os
from dataclasses import dataclass

DEFAULT_BASE_URL = "https://api.sarvam.ai/v2"
DEFAULT_MODEL = "sarvam-105b"
DEFAULT_TIMEOUT = 120.0
DEFAULT_MAX_STEPS = 40


class ConfigError(ValueError):
    """Raised when required configuration or credentials are missing or invalid."""


@dataclass(frozen=True)
class LLMConfig:
    """Resolved runtime settings for talking to Sarvam AI."""

    api_key: str
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    timeout: float = DEFAULT_TIMEOUT
    max_steps: int = DEFAULT_MAX_STEPS

    @classmethod
    def from_env(
        cls,
        model: str | None = None,
        base_url: str | None = None,
    ) -> LLMConfig:
        """Load and validate configuration from explicit overrides and env vars."""
        api_key = (os.getenv("SARVAM_API_KEY") or "").strip()
        if not api_key:
            raise ConfigError(
                "Missing SARVAM_API_KEY. Export it in your shell before running shunya."
            )

        resolved_url = (
            base_url or os.getenv("SHUNYA_BASE_URL") or DEFAULT_BASE_URL
        ).rstrip("/")
        resolved_model = (model or os.getenv("SHUNYA_MODEL") or DEFAULT_MODEL).strip()

        return cls(
            api_key=api_key,
            base_url=resolved_url,
            model=resolved_model,
        )
