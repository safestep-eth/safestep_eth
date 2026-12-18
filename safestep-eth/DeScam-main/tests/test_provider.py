"""HTTP transport tests for OpenAICompatibleProvider (NVIDIA NIM client)."""

from __future__ import annotations

import json
import httpx
import pytest

from descam import (
    ConfigurationError,
    DetectorConfig,
    OpenAICompatibleProvider,
    ProviderError,
    ProviderRateLimitError,
    ProviderResponseError,
)


def _make_config(**overrides) -> DetectorConfig:
    defaults = {
        "api_key": "nvapi-test-key",
        "base_url": "https://integrate.api.nvidia.com/v1",
        "model": "nvidia/nemotron-3.5-bolt-e4b",
        "max_retries": 2,
        "timeout_seconds": 5.0,
    }
    defaults.update(overrides)
    return DetectorConfig(**defaults)


async def test_provider_sends_expected_nim_payload_and_parses_usage() -> None:
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(
            200,
            json={
                "model": "nvidia/nemotron-3.5-lightning-30b-a3b",
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": '{"risk_score": 0.9, "confidence": 0.95, "category": "phishing", "red_flags": ["Urgency"], "summary": "Phishing."}',
                        }
                    }
                ],
                "usage": {
                    "prompt_tokens": 110,
                    "completion_tokens": 35,
                    "total_tokens": 145,
                },
            },
        )

    client = httpx.AsyncClient(
        base_url="https://integrate.api.nvidia.com/v1",
        transport=httpx.MockTransport(handler),
    )
    provider = OpenAICompatibleProvider(_make_config(), http_client=client)

    completion = await provider.complete([{"role": "user", "content": "hello"}])
    await client.aclose()

    assert len(captured) == 1
    req = captured[0]
    assert req.url.path == "/v1/chat/completions"
    assert req.headers["authorization"] == "Bearer nvapi-test-key"
    body = json.loads(req.content)
    assert body["model"] == "nvidia/nemotron-3.5-bolt-e4b"
    assert body["response_format"] == {"type": "json_object"}
    assert completion.usage is not None
    assert completion.usage.total_tokens == 145


async def test_provider_raises_configuration_error_without_api_key(monkeypatch) -> None:
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    monkeypatch.delenv("DESCAM_API_KEY", raising=False)
    cfg = DetectorConfig(api_key=None)
    provider = OpenAICompatibleProvider(cfg)
    try:
        with pytest.raises(ConfigurationError):
            await provider.complete([{"role": "user", "content": "test"}])
    finally:
        await provider.aclose()


async def test_provider_retries_503_and_falls_back_from_response_format() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        body = json.loads(request.content)
        if attempts == 1:
            return httpx.Response(400, json={"error": {"message": "response_format is unsupported"}})
        if attempts == 2:
            return httpx.Response(503, json={"error": "temporarily unavailable"})
        assert "response_format" not in body
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"risk_score": 0.1, "confidence": 0.9, "category": "none", "red_flags": [], "summary": "Safe."}'}}]
            },
        )

    client = httpx.AsyncClient(
        base_url="https://integrate.api.nvidia.com/v1",
        transport=httpx.MockTransport(handler),
    )
    provider = OpenAICompatibleProvider(_make_config(max_retries=2), http_client=client)

    completion = await provider.complete([{"role": "user", "content": "test"}])
    await client.aclose()

    assert attempts == 3
    assert '"risk_score": 0.1' in completion.content


async def test_provider_raises_rate_limit_after_retries_exhausted() -> None:
    attempts = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(429, headers={"Retry-After": "0"}, json={"error": "rate limit"})

    client = httpx.AsyncClient(
        base_url="https://integrate.api.nvidia.com/v1",
        transport=httpx.MockTransport(handler),
    )
    provider = OpenAICompatibleProvider(_make_config(max_retries=1), http_client=client)

    with pytest.raises(ProviderRateLimitError):
        await provider.complete([{"role": "user", "content": "test"}])
    await client.aclose()
    assert attempts == 2


async def test_provider_does_not_retry_401_and_validates_empty_choices() -> None:
    attempts = 0

    def handler_401(_: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(401, json={"error": {"message": "Invalid API key"}})

    client_401 = httpx.AsyncClient(
        base_url="https://integrate.api.nvidia.com/v1",
        transport=httpx.MockTransport(handler_401),
    )
    provider_401 = OpenAICompatibleProvider(_make_config(max_retries=2), http_client=client_401)
    with pytest.raises(ProviderError, match="Invalid API key"):
        await provider_401.complete([{"role": "user", "content": "test"}])
    await client_401.aclose()
    assert attempts == 1

    def handler_empty(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": []})

    client_empty = httpx.AsyncClient(
        base_url="https://integrate.api.nvidia.com/v1",
        transport=httpx.MockTransport(handler_empty),
    )
    provider_empty = OpenAICompatibleProvider(_make_config(), http_client=client_empty)
    with pytest.raises(ProviderResponseError):
        await provider_empty.complete([{"role": "user", "content": "test"}])
    await client_empty.aclose()

    def handler_reasoning_cutoff(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "length",
                        "message": {"content": None, "reasoning_content": "thinking..."},
                    }
                ]
            },
        )

    client_cutoff = httpx.AsyncClient(
        base_url="https://integrate.api.nvidia.com/v1",
        transport=httpx.MockTransport(handler_reasoning_cutoff),
    )
    provider_cutoff = OpenAICompatibleProvider(_make_config(), http_client=client_cutoff)
    with pytest.raises(ProviderResponseError, match="max_tokens"):
        await provider_cutoff.complete([{"role": "user", "content": "test"}])
    await client_cutoff.aclose()
