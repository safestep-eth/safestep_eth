"""LLM provider abstractions and OpenAI-compatible NVIDIA NIM client."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import random
from typing import Any, Protocol, runtime_checkable

import httpx

from descam.config import DetectorConfig
from descam.exceptions import (
    ConfigurationError,
    ProviderError,
    ProviderRateLimitError,
    ProviderResponseError,
)
from descam.models import TokenUsage

_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


@dataclass(slots=True)
class ProviderCompletion:
    """Raw text completion and optional token accounting from an LLM provider."""

    content: str
    model: str
    usage: TokenUsage | None = None


@runtime_checkable
class LLMProvider(Protocol):
    """Protocol for pluggable LLM backends."""

    model: str

    async def complete(self, messages: list[dict[str, str]]) -> ProviderCompletion:
        """Send chat messages and return the assistant text completion."""
        ...

    async def aclose(self) -> None:
        """Release underlying network resources."""
        ...


class OpenAICompatibleProvider:
    """Async client for NVIDIA NIM and any OpenAI-compatible `/chat/completions` API."""

    def __init__(
        self,
        config: DetectorConfig,
        *,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._config = config
        self.model = config.model
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(
            base_url=config.base_url,
            timeout=httpx.Timeout(config.timeout_seconds),
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def complete(self, messages: list[dict[str, str]]) -> ProviderCompletion:
        api_key = self._config.resolve_api_key()
        if not api_key:
            raise ConfigurationError(
                "Missing API key. Set NVIDIA_API_KEY or DESCAM_API_KEY, "
                "or pass api_key to ScamDetector."
            )

        payload: dict[str, Any] = {
            "model": self._config.model,
            "messages": messages,
            "temperature": self._config.temperature,
            "max_tokens": self._config.max_tokens,
            "stream": False,
            "response_format": {"type": "json_object"},
        }
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

        last_error: Exception | None = None
        use_response_format = True

        for attempt in range(self._config.max_retries + 1):
            request_payload = dict(payload)
            if not use_response_format:
                request_payload.pop("response_format", None)

            try:
                response = await self._client.post(
                    "/chat/completions",
                    json=request_payload,
                    headers=headers,
                )
            except (httpx.TimeoutException, httpx.NetworkError) as exc:
                last_error = exc
                if attempt < self._config.max_retries:
                    await self._backoff(attempt)
                    continue
                raise ProviderError(
                    f"Network error calling LLM provider: {exc}"
                ) from exc

            # Some OpenAI-compatible backends reject response_format; retry once without it.
            if (
                response.status_code == 400
                and use_response_format
                and "response_format" in response.text.lower()
            ):
                use_response_format = False
                continue

            if response.status_code in _RETRYABLE_STATUS_CODES:
                last_error = ProviderError(
                    f"Upstream provider returned HTTP {response.status_code}",
                    status_code=response.status_code,
                )
                if attempt < self._config.max_retries:
                    retry_after = _parse_retry_after(response.headers.get("Retry-After"))
                    await self._backoff(attempt, retry_after=retry_after)
                    continue
                if response.status_code == 429:
                    raise ProviderRateLimitError(
                        "Upstream provider rate limit exceeded (HTTP 429).",
                        status_code=429,
                    )
                raise last_error

            if response.status_code >= 400:
                detail = _safe_error_detail(response)
                raise ProviderError(
                    f"Upstream provider rejected request (HTTP {response.status_code}): {detail}",
                    status_code=response.status_code,
                )

            return _parse_chat_completion(response, default_model=self._config.model)

        raise ProviderError(f"Upstream provider failed: {last_error}")

    async def _backoff(self, attempt: int, *, retry_after: float | None = None) -> None:
        if retry_after is not None:
            delay = min(retry_after, 10.0)
        else:
            delay = min(0.5 * (2**attempt) + random.uniform(0.0, 0.25), 8.0)
        await asyncio.sleep(delay)


def _parse_retry_after(header_value: str | None) -> float | None:
    if not header_value:
        return None
    try:
        parsed = float(header_value.strip())
        return max(0.0, parsed)
    except ValueError:
        return None


def _safe_error_detail(response: httpx.Response) -> str:
    try:
        body = response.json()
        if isinstance(body, dict):
            err = body.get("error") or body.get("detail") or body.get("message")
            if isinstance(err, dict):
                return str(err.get("message") or err)[:300]
            if err:
                return str(err)[:300]
    except ValueError:
        pass
    return response.text.strip()[:300] or "Unknown upstream error"


def _parse_chat_completion(
    response: httpx.Response, *, default_model: str
) -> ProviderCompletion:
    try:
        data = response.json()
    except ValueError as exc:
        raise ProviderResponseError("Upstream provider returned non-JSON HTTP body.") from exc

    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ProviderResponseError("Upstream provider response contained no choices.")

    choice = choices[0]
    message = choice.get("message") or {}
    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        finish_reason = choice.get("finish_reason")
        if finish_reason == "length" and message.get("reasoning_content"):
            raise ProviderResponseError(
                "Upstream reasoning model exhausted max_tokens before producing JSON content. "
                "Increase DESCAM_MAX_TOKENS or use a non-reasoning model like nvidia/nemotron-3.5-bolt-e4b."
            )
        raise ProviderResponseError("Upstream provider returned an empty message content.")

    usage_raw = data.get("usage")
    usage: TokenUsage | None = None
    if isinstance(usage_raw, dict):
        usage = TokenUsage(
            prompt_tokens=usage_raw.get("prompt_tokens"),
            completion_tokens=usage_raw.get("completion_tokens"),
            total_tokens=usage_raw.get("total_tokens"),
        )

    return ProviderCompletion(
        content=content,
        model=str(data.get("model") or default_model),
        usage=usage,
    )
