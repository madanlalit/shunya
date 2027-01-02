"""Sarvam AI HTTP/SSE client built on httpx2."""

from __future__ import annotations

import asyncio
import json
import math
import random
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Self

import httpx2

from shunya.config import LLMConfig
from shunya.core.models import ModelInfo, normalize_api_models

RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
DEFAULT_MAX_RETRIES = 3
DEFAULT_RETRY_BASE_DELAY = 0.5
DEFAULT_RETRY_MAX_DELAY = 10.0
DEFAULT_MAX_RETRY_AFTER = 60.0


class APIError(RuntimeError):
    """Raised when the model API returns an HTTP or network error."""


@dataclass(frozen=True)
class TokenUsage:
    """Token counts reported by the model API."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cached_tokens: int = 0


@dataclass(frozen=True)
class ToolCall:
    """Normalized function call requested by the model."""

    id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class ModelResponse:
    """Normalized result of a single chat completion call."""

    content: str
    usage: TokenUsage = field(default_factory=TokenUsage)
    tool_calls: tuple[ToolCall, ...] = ()
    finish_reason: str | None = None
    reasoning: str = ""


class LLMClient:
    """Minimal, connection-pooling async client for OpenAI-compatible /chat/completions."""

    def __init__(
        self,
        config: LLMConfig,
        http_client: httpx2.AsyncClient | None = None,
        *,
        max_retries: int = DEFAULT_MAX_RETRIES,
        retry_base_delay: float = DEFAULT_RETRY_BASE_DELAY,
        retry_max_delay: float = DEFAULT_RETRY_MAX_DELAY,
        max_retry_after: float = DEFAULT_MAX_RETRY_AFTER,
    ) -> None:
        self.config = config
        self._owns_http = http_client is None
        self._max_retries = max(0, max_retries)
        self._retry_base_delay = max(0.0, retry_base_delay)
        self._retry_max_delay = max(0.0, retry_max_delay)
        self._max_retry_after = max(self._retry_max_delay, max_retry_after)
        self._http = http_client or httpx2.AsyncClient(
            base_url=config.base_url,
            headers={"Authorization": f"Bearer {config.api_key}"},
            timeout=config.timeout,
        )

    async def aclose(self) -> None:
        """Close the underlying HTTP connection pool if owned by this client."""
        if self._owns_http:
            await self._http.aclose()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def list_models(
        self,
        *,
        etag: str | None = None,
        timeout: float = 8.0,
    ) -> tuple[list[ModelInfo] | None, str | None]:
        """Fetch serverless chat models from /models with optional ETag revalidation.

        Returns ``(None, etag)`` on HTTP 304 Not Modified; otherwise returns
        ``(models, response_etag)``.
        """
        headers = {"If-None-Match": etag} if etag else None
        try:
            resp = await self._http.get("/models", headers=headers, timeout=timeout)
            if resp.status_code == 304:
                return None, etag
            resp.raise_for_status()
        except httpx2.HTTPStatusError as exc:
            detail = exc.response.text.strip()[:300]
            raise APIError(
                f"Sarvam API HTTP {exc.response.status_code}: {detail}"
            ) from exc
        except httpx2.RequestError as exc:
            raise APIError(f"Network error fetching models: {exc}") from exc

        try:
            data = resp.json()
        except ValueError as exc:
            raise APIError(f"Sarvam API returned invalid models JSON: {exc}") from exc
        resp_etag = resp.headers.get("etag")
        return normalize_api_models(data), (resp_etag.strip() if resp_etag else None)

    async def chat(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        reasoning_effort: str | None = None,
        session_affinity: str | None = None,
        on_delta: Callable[[str], None] | None = None,
        on_reasoning: Callable[[str], None] | None = None,
        on_retry: Callable[[int, int, float, str], None] | None = None,
    ) -> ModelResponse:
        """Send one chat completion request, streaming SSE when callbacks are set."""
        payload: dict[str, Any] = {
            "model": model or self.config.model,
            "messages": messages,
        }
        if tools:
            payload["tools"] = tools
            if tool_choice is not None:
                payload["tool_choice"] = tool_choice
        if reasoning_effort:
            payload["reasoning_effort"] = reasoning_effort
        streaming = on_delta is not None or on_reasoning is not None
        if streaming:
            payload["stream"] = True
            payload["stream_options"] = {"include_usage": True}

        req_headers: dict[str, str] = {}
        if session_affinity:
            req_headers["x-session-affinity"] = session_affinity

        emitted = False

        def _wrap_callback(
            cb: Callable[[str], None] | None,
        ) -> Callable[[str], None] | None:
            if cb is None:
                return None

            def _wrapped(chunk: str) -> None:
                nonlocal emitted
                emitted = True
                cb(chunk)

            return _wrapped

        wrapped_delta = _wrap_callback(on_delta)
        wrapped_reasoning = _wrap_callback(on_reasoning)

        for attempt in range(self._max_retries + 1):
            suffix = f" (after {attempt + 1} attempts)" if attempt > 0 else ""
            try:
                if not streaming:
                    resp = await self._http.post(
                        "/chat/completions",
                        json=payload,
                        headers=req_headers or None,
                    )
                    resp.raise_for_status()
                    try:
                        data = resp.json()
                    except ValueError as exc:
                        raise APIError(
                            f"Sarvam API returned invalid JSON: {exc}"
                        ) from exc
                    return self._parse_response(data)

                async with self._http.stream(
                    "POST",
                    "/chat/completions",
                    json=payload,
                    headers={"Accept": "text/event-stream", **req_headers},
                ) as resp:
                    if resp.is_error:
                        await resp.aread()
                        resp.raise_for_status()
                    return await self._parse_stream(
                        resp,
                        on_delta=wrapped_delta,
                        on_reasoning=wrapped_reasoning,
                    )
            except httpx2.HTTPStatusError as exc:
                status = exc.response.status_code
                can_retry = (
                    status in RETRYABLE_STATUS_CODES
                    and not emitted
                    and attempt < self._max_retries
                )
                if can_retry:
                    retry_after = _parse_retry_after(
                        exc.response.headers.get("retry-after")
                    )
                    delay = _retry_delay(
                        attempt,
                        self._retry_base_delay,
                        self._retry_max_delay,
                        retry_after=retry_after,
                        max_retry_after=self._max_retry_after,
                    )
                    if on_retry is not None:
                        reason = _format_http_retry_reason(
                            exc.response, retry_after=retry_after, delay=delay
                        )
                        on_retry(attempt + 1, self._max_retries, delay, reason)
                    await asyncio.sleep(delay)
                    continue
                detail = exc.response.text.strip()[:500]
                raise APIError(
                    f"Sarvam API HTTP {status}: {detail}{suffix}"
                ) from exc
            except httpx2.RequestError as exc:
                if not emitted and attempt < self._max_retries:
                    delay = _retry_delay(
                        attempt,
                        self._retry_base_delay,
                        self._retry_max_delay,
                    )
                    if on_retry is not None:
                        on_retry(attempt + 1, self._max_retries, delay, "connection error")
                    await asyncio.sleep(delay)
                    continue
                raise APIError(
                    f"Network error talking to Sarvam API: {exc}{suffix}"
                ) from exc

        raise AssertionError("unreachable")

    @staticmethod
    def _parse_response(data: dict[str, Any]) -> ModelResponse:
        choices = data.get("choices") or []
        choice = choices[0] if choices else {}
        message = choice.get("message") or {}
        raw_calls = message.get("tool_calls") or []
        tool_calls = tuple(
            _normalize_tool_call(tc, idx) for idx, tc in enumerate(raw_calls)
        )
        reasoning = _extract_reasoning(message)
        return ModelResponse(
            content=message.get("content") or "",
            usage=_parse_usage(data.get("usage")),
            tool_calls=tool_calls,
            finish_reason=choice.get("finish_reason"),
            reasoning=reasoning,
        )

    @staticmethod
    async def _parse_stream(
        resp: httpx2.Response,
        on_delta: Callable[[str], None] | None = None,
        on_reasoning: Callable[[str], None] | None = None,
    ) -> ModelResponse:
        chunks: list[str] = []
        reasoning_chunks: list[str] = []
        usage = TokenUsage()
        finish_reason: str | None = None
        tc_buffers: dict[int, dict[str, str]] = {}

        async for line in resp.aiter_lines():
            if not line or not line.startswith("data:"):
                continue
            payload_str = line[5:].strip()
            if payload_str == "[DONE]":
                break

            try:
                event = json.loads(payload_str)
            except json.JSONDecodeError as exc:
                raise APIError(
                    f"Sarvam API returned invalid SSE JSON: {exc}"
                ) from exc
            if not isinstance(event, dict):
                raise APIError(
                    f"Sarvam API returned unexpected SSE event: {event!r}"
                )
            if event.get("error"):
                err = event["error"]
                msg = (
                    err.get("message", str(err))
                    if isinstance(err, dict)
                    else str(err)
                )
                raise APIError(f"Sarvam API stream error: {msg}")
            choices = event.get("choices") or []
            if choices and isinstance(choices[0], dict):
                choice = choices[0]
                if choice.get("finish_reason") is not None:
                    finish_reason = choice["finish_reason"]
                delta = choice.get("delta")
                if not isinstance(delta, dict):
                    delta = {}
                reasoning_text = _extract_reasoning(delta)
                if reasoning_text:
                    reasoning_chunks.append(reasoning_text)
                    if on_reasoning is not None:
                        on_reasoning(reasoning_text)
                text = delta.get("content")
                if isinstance(text, str) and text:
                    chunks.append(text)
                    if on_delta is not None:
                        on_delta(text)
                for tc_delta in delta.get("tool_calls") or []:
                    if not isinstance(tc_delta, dict):
                        continue
                    raw_idx = tc_delta.get("index")
                    idx = (
                        raw_idx
                        if isinstance(raw_idx, int) and not isinstance(raw_idx, bool)
                        else 0
                    )
                    buf = tc_buffers.setdefault(
                        idx, {"id": "", "name": "", "arguments": ""}
                    )
                    tc_id = tc_delta.get("id")
                    if isinstance(tc_id, str) and tc_id and not buf["id"]:
                        buf["id"] = tc_id
                    fn = tc_delta.get("function")
                    if isinstance(fn, dict):
                        fn_name = fn.get("name")
                        if isinstance(fn_name, str) and fn_name:
                            buf["name"] += fn_name
                        fn_args = fn.get("arguments")
                        if isinstance(fn_args, str) and fn_args:
                            buf["arguments"] += fn_args

            if event.get("usage"):
                usage = _parse_usage(event["usage"])

        tool_calls = tuple(
            ToolCall(
                id=buf["id"] or f"call_{idx}",
                name=buf["name"],
                arguments=buf["arguments"],
            )
            for idx, buf in sorted(tc_buffers.items())
        )
        return ModelResponse(
            content="".join(chunks),
            usage=usage,
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            reasoning="".join(reasoning_chunks),
        )


def _format_http_retry_reason(
    resp: httpx2.Response,
    *,
    retry_after: float | None,
    delay: float,
) -> str:
    base = f"HTTP {resp.status_code}"
    detail = ""
    try:
        data = resp.json()
    except ValueError:
        data = None
    if isinstance(data, dict):
        err = data.get("error")
        if isinstance(err, dict):
            msg = err.get("message") or err.get("code")
        else:
            msg = err if isinstance(err, str) else None
        msg = msg or data.get("message") or data.get("detail")
        if isinstance(msg, str):
            detail = " ".join(msg.split())
    if len(detail) > 80:
        detail = detail[:79] + "…"
    reason = f"{base}: {detail}" if detail else base
    if retry_after is not None and retry_after > delay + 0.5:
        reason = f"{reason} (retry-after {retry_after:.0f}s)"
    return reason


def _parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    stripped = value.strip()
    try:
        seconds = float(stripped)
    except ValueError:
        try:
            dt = parsedate_to_datetime(stripped)
        except (TypeError, ValueError):
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return max(0.0, (dt - datetime.now(timezone.utc)).total_seconds())
    if not math.isfinite(seconds):
        return None
    return max(0.0, seconds)


def _retry_delay(
    attempt: int,
    base_delay: float,
    max_delay: float,
    *,
    retry_after: float | None = None,
    max_retry_after: float = DEFAULT_MAX_RETRY_AFTER,
) -> float:
    if retry_after is not None:
        return min(max_retry_after, retry_after)
    exp = min(max_delay, base_delay * (2**attempt))
    return min(max_delay, exp * random.uniform(0.8, 1.2))


def _extract_reasoning(mapping: dict[str, Any]) -> str:
    raw = mapping.get("reasoning_content")
    if not isinstance(raw, str):
        raw = mapping.get("reasoning")
    return raw if isinstance(raw, str) else ""


def _normalize_tool_call(raw: dict[str, Any], index: int) -> ToolCall:
    fn = raw.get("function") or {}
    args = fn.get("arguments")
    if isinstance(args, dict):
        args_str = json.dumps(args)
    else:
        args_str = args or ""
    return ToolCall(
        id=raw.get("id") or f"call_{index}",
        name=fn.get("name") or "",
        arguments=args_str,
    )


def parse_non_negative_int(value: Any) -> int:
    """Return value if it is a non-negative int (excluding bool), else 0."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return 0
    return value


def _parse_usage(raw: dict[str, Any] | None) -> TokenUsage:
    if not raw or not isinstance(raw, dict):
        return TokenUsage()
    prompt = parse_non_negative_int(raw.get("prompt_tokens"))
    completion = parse_non_negative_int(raw.get("completion_tokens"))
    total = parse_non_negative_int(raw.get("total_tokens")) or (prompt + completion)
    details = raw.get("prompt_tokens_details")
    cached = (
        parse_non_negative_int(details.get("cached_tokens"))
        if isinstance(details, dict)
        else 0
    )
    return TokenUsage(
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=total,
        cached_tokens=cached,
    )
