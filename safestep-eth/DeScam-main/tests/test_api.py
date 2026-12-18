"""FastAPI endpoint and embeddable router tests."""

from __future__ import annotations

import json
from fastapi import FastAPI
import httpx

from descam import (
    ConfigurationError,
    DetectorConfig,
    ProviderCompletion,
    ProviderError,
    ProviderRateLimitError,
    ScamDetector,
    create_app,
    create_router,
    register_exception_handlers,
)


class StubProvider:
    def __init__(self, outcome: str | Exception) -> None:
        self.model = "nvidia/nemotron-3.5-lightning-30b-a3b"
        self._outcome = outcome

    async def complete(self, messages: list[dict[str, str]]) -> ProviderCompletion:
        if isinstance(self._outcome, Exception):
            raise self._outcome
        return ProviderCompletion(content=self._outcome, model=self.model)

    async def aclose(self) -> None:
        return None


def _client_for(app: FastAPI) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    )


async def test_health_endpoint_reports_configuration_state(monkeypatch) -> None:
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    monkeypatch.delenv("DESCAM_API_KEY", raising=False)

    unconfigured_app = create_app(DetectorConfig(api_key=None, min_chars=15))
    async with _client_for(unconfigured_app) as client:
        res = await client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "degraded"
    assert body["configured"] is False
    assert body["min_chars"] == 15

    configured_app = create_app(DetectorConfig(api_key="nvapi-123"))
    async with _client_for(configured_app) as client:
        res2 = await client.get("/health")
    assert res2.status_code == 200
    assert res2.json()["status"] == "ok"
    assert res2.json()["configured"] is True


async def test_detect_endpoint_success_and_validation_errors() -> None:
    scam_payload = json.dumps(
        {
            "risk_score": 0.95,
            "confidence": 0.98,
            "category": "phishing",
            "red_flags": ["Urgent parcel fee", "Lookalike tracking domain"],
            "summary": "Parcel delivery phishing link.",
        }
    )
    cfg = DetectorConfig(api_key="nvapi-test", min_chars=15, max_chars=200)
    detector = ScamDetector(config=cfg, provider=StubProvider(scam_payload))
    app = create_app(cfg, detector=detector)

    async with _client_for(app) as client:
        ok_res = await client.post(
            "/v1/detect",
            json={
                "text": "USPS: Your package has an unpaid fee. Pay at http://usps-fee.co",
                "channel": "sms",
            },
        )
        assert ok_res.status_code == 200
        data = ok_res.json()
        assert data["is_scam"] is True
        assert data["verdict"] == "scam"
        assert data["recommended_action"] == "block"

        short_res = await client.post("/v1/detect", json={"text": "  hello!  "})
        assert short_res.status_code == 422
        short_body = short_res.json()
        assert short_body["code"] == "INPUT_TOO_SHORT"
        assert short_body["details"] == {"min_chars": 15, "actual_chars": 6}

        long_res = await client.post("/v1/detect", json={"text": "a" * 201})
        assert long_res.status_code == 422
        assert long_res.json()["code"] == "INPUT_TOO_LONG"


async def test_detect_endpoint_maps_provider_and_config_errors() -> None:
    cfg = DetectorConfig(api_key="nvapi-test")

    for exc, expected_status, expected_code in [
        (ConfigurationError("no key"), 503, "CONFIGURATION_ERROR"),
        (ProviderRateLimitError("slow down", status_code=429), 429, "PROVIDER_RATE_LIMIT"),
        (ProviderError("upstream down", status_code=502), 502, "PROVIDER_ERROR"),
    ]:
        detector = ScamDetector(config=cfg, provider=StubProvider(exc))
        app = create_app(cfg, detector=detector)
        async with _client_for(app) as client:
            res = await client.post(
                "/v1/detect",
                json={"text": "Verify your account password immediately to avoid closure."},
            )
        assert res.status_code == expected_status
        assert res.json()["code"] == expected_code


async def test_batch_endpoint_handles_mixed_items_and_size_limit() -> None:
    safe_payload = json.dumps(
        {
            "risk_score": 0.08,
            "confidence": 0.91,
            "category": "none",
            "red_flags": [],
            "summary": "Normal message.",
        }
    )
    cfg = DetectorConfig(api_key="nvapi-test", min_chars=15, max_batch_size=2)
    detector = ScamDetector(config=cfg, provider=StubProvider(safe_payload))
    app = create_app(cfg, detector=detector)

    async with _client_for(app) as client:
        res = await client.post(
            "/v1/detect/batch",
            json={
                "items": [
                    {"text": "See you at the coffee shop at 3pm!", "channel": "chat"},
                    {"text": "too short"},
                ]
            },
        )
        assert res.status_code == 200
        body = res.json()
        assert body["total"] == 2
        assert body["succeeded"] == 1
        assert body["failed"] == 1
        assert body["results"][0]["ok"] is True
        assert body["results"][1]["error_code"] == "INPUT_TOO_SHORT"

        too_many = await client.post(
            "/v1/detect/batch",
            json={
                "items": [
                    {"text": "Message number one is long enough."},
                    {"text": "Message number two is long enough."},
                    {"text": "Message number three is too many."},
                ]
            },
        )
        assert too_many.status_code == 422
        assert too_many.json()["code"] == "BATCH_TOO_LARGE"


async def test_router_can_be_mounted_inside_existing_fastapi_app() -> None:
    payload = json.dumps(
        {
            "risk_score": 0.88,
            "confidence": 0.93,
            "category": "impersonation",
            "red_flags": ["CEO gift card request"],
            "summary": "CEO impersonation gift card scam.",
        }
    )
    cfg = DetectorConfig(api_key="nvapi-test", min_chars=12)
    detector = ScamDetector(config=cfg, provider=StubProvider(payload))

    host_app = FastAPI(title="MyExistingApp")
    register_exception_handlers(host_app)
    host_app.include_router(create_router(detector), prefix="/security")

    async with _client_for(host_app) as client:
        res = await client.post(
            "/security/v1/detect",
            json={
                "text": "Hi it's the CEO, I'm in a meeting. Buy 5 Apple gift cards urgently.",
                "channel": "email",
            },
        )
        assert res.status_code == 200
        assert res.json()["category"] == "impersonation"

        short_res = await client.post("/security/v1/detect", json={"text": "hey"})
        assert short_res.status_code == 422
        assert short_res.json()["code"] == "INPUT_TOO_SHORT"
