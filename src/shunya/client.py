"""Sarvam AI HTTP/SSE client built on httpx2."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Self

import httpx2

from shunya.config import LLMConfig


class APIError(RuntimeError):
    """Raised when the model API returns an HTTP or network error."""


@dataclass(frozen=True)
class TokenUsage:
    """Token counts reported by the model API."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


@dataclass(frozen=True)
class ModelResponse:
    """Normalized result of a single chat completion call."""

    content: str
    usage: TokenUsage = field(default_factory=TokenUsage)
    raw_message: dict[str, Any] = field(default_factory=dict)


class LLMClient:
    """Minimal, connection-pooling client for OpenAI-compatible /chat/completions."""

    def __init__(
        self,
        config: LLMConfig,
        http_client: httpx2.Client | None = None,
    ) -> None:
        self.config = config
        self._owns_http = http_client is None
        self._http = http_client or httpx2.Client(
            base_url=config.base_url,
            headers={"Authorization": f"Bearer {config.api_key}"},
            timeout=config.timeout,
        )

    def close(self) -> None:
        """Close the underlying HTTP connection pool if owned by this client."""
        if self._owns_http:
            self._http.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def chat(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
        on_delta: Callable[[str], None] | None = None,
    ) -> ModelResponse:
        """Send one chat completion request, streaming SSE text when on_delta is set."""
        payload: dict[str, Any] = {
            "model": model or self.config.model,
            "messages": messages,
        }
        if on_delta is not None:
            payload["stream"] = True
            payload["stream_options"] = {"include_usage": True}

        try:
            if on_delta is None:
                resp = self._http.post("/chat/completions", json=payload)
                resp.raise_for_status()
                return self._parse_response(resp.json())

            with self._http.stream("POST", "/chat/completions", json=payload) as resp:
                if resp.is_error:
                    resp.read()
                    resp.raise_for_status()
                return self._parse_stream(resp, on_delta)
        except httpx2.HTTPStatusError as exc:
            detail = exc.response.text.strip()
            raise APIError(
                f"Sarvam API HTTP {exc.response.status_code}: {detail}"
            ) from exc
        except httpx2.RequestError as exc:
            raise APIError(f"Network error talking to Sarvam API: {exc}") from exc

    @staticmethod
    def _parse_response(data: dict[str, Any]) -> ModelResponse:
        choices = data.get("choices") or []
        message = choices[0].get("message", {}) if choices else {}
        return ModelResponse(
            content=message.get("content") or "",
            usage=_parse_usage(data.get("usage")),
            raw_message=message,
        )

    @staticmethod
    def _parse_stream(
        resp: httpx2.Response,
        on_delta: Callable[[str], None],
    ) -> ModelResponse:
        chunks: list[str] = []
        usage = TokenUsage()

        for line in resp.iter_lines():
            if not line or not line.startswith("data:"):
                continue
            payload_str = line[5:].strip()
            if payload_str == "[DONE]":
                break

            event = json.loads(payload_str)
            choices = event.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                text = delta.get("content")
                if text:
                    chunks.append(text)
                    on_delta(text)

            if event.get("usage"):
                usage = _parse_usage(event["usage"])

        content = "".join(chunks)
        return ModelResponse(
            content=content,
            usage=usage,
            raw_message={"role": "assistant", "content": content},
        )


def _parse_usage(raw: dict[str, Any] | None) -> TokenUsage:
    if not raw:
        return TokenUsage()
    return TokenUsage(
        prompt_tokens=raw.get("prompt_tokens") or 0,
        completion_tokens=raw.get("completion_tokens") or 0,
        total_tokens=raw.get("total_tokens") or 0,
    )
