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
    ) -> None:
        self.config = config
        self._owns_http = http_client is None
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

    async def chat(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        on_delta: Callable[[str], None] | None = None,
        on_reasoning: Callable[[str], None] | None = None,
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
        streaming = on_delta is not None or on_reasoning is not None
        if streaming:
            payload["stream"] = True
            payload["stream_options"] = {"include_usage": True}

        try:
            if not streaming:
                resp = await self._http.post("/chat/completions", json=payload)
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
                headers={"Accept": "text/event-stream"},
            ) as resp:
                if resp.is_error:
                    await resp.aread()
                    resp.raise_for_status()
                return await self._parse_stream(
                    resp,
                    on_delta=on_delta,
                    on_reasoning=on_reasoning,
                )
        except httpx2.HTTPStatusError as exc:
            detail = exc.response.text.strip()[:500]
            raise APIError(
                f"Sarvam API HTTP {exc.response.status_code}: {detail}"
            ) from exc
        except httpx2.RequestError as exc:
            raise APIError(f"Network error talking to Sarvam API: {exc}") from exc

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
                    if isinstance(tc_id, str) and tc_id:
                        buf["id"] += tc_id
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


def _parse_usage(raw: dict[str, Any] | None) -> TokenUsage:
    if not raw or not isinstance(raw, dict):
        return TokenUsage()
    prompt = raw.get("prompt_tokens") or 0
    completion = raw.get("completion_tokens") or 0
    total = raw.get("total_tokens") or (prompt + completion)
    return TokenUsage(
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=total,
    )
