"""Core reusable ScamDetector class."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
import json
import re
from typing import Any

from descam.config import DetectorConfig
from descam.exceptions import (
    DeScamError,
    InputTooLongError,
    InputTooShortError,
    ProviderResponseError,
)
from descam.models import (
    BatchDetectionItem,
    Channel,
    DetectionRequest,
    DetectionResult,
    RecommendedAction,
    ScamCategory,
    Verdict,
)
from descam.prompts import build_messages
from descam.provider import LLMProvider, OpenAICompatibleProvider

_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


class ScamDetector:
    """Reusable LLM-powered scam detector.

    Can be embedded directly into any Python application (async or sync) or
    mounted behind the FastAPI HTTP service.
    """

    def __init__(
        self,
        config: DetectorConfig | None = None,
        *,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        min_chars: int | None = None,
        max_chars: int | None = None,
        scam_threshold: float | None = None,
        provider: LLMProvider | None = None,
    ) -> None:
        base_config = config or DetectorConfig()
        overrides: dict[str, Any] = {}
        if api_key is not None:
            overrides["api_key"] = api_key
        if model is not None:
            overrides["model"] = model
        if base_url is not None:
            overrides["base_url"] = base_url
        if min_chars is not None:
            overrides["min_chars"] = min_chars
        if max_chars is not None:
            overrides["max_chars"] = max_chars
        if scam_threshold is not None:
            overrides["scam_threshold"] = scam_threshold

        self.config = base_config.model_copy(update=overrides) if overrides else base_config
        self._provider: LLMProvider = provider or OpenAICompatibleProvider(self.config)

    @classmethod
    def from_env(cls) -> ScamDetector:
        """Create a detector initialized from environment variables / `.env`."""
        return cls(config=DetectorConfig())

    async def __aenter__(self) -> ScamDetector:
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close the underlying LLM provider resources."""
        await self._provider.aclose()

    def validate_text(self, text: str) -> str:
        """Trim and enforce minimum and maximum character limits."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        cleaned = text.strip()
        length = len(cleaned)
        if length < self.config.min_chars:
            raise InputTooShortError(actual_chars=length, min_chars=self.config.min_chars)
        if length > self.config.max_chars:
            raise InputTooLongError(actual_chars=length, max_chars=self.config.max_chars)
        return cleaned

    async def analyze(
        self,
        text: str,
        *,
        channel: Channel | str = Channel.OTHER,
        context: str | None = None,
    ) -> DetectionResult:
        """Analyze a single message asynchronously and return a structured DetectionResult."""
        cleaned = self.validate_text(text)
        normalized_channel = (
            channel if isinstance(channel, Channel) else Channel(channel)
        )
        messages = build_messages(
            cleaned, channel=normalized_channel, context=context
        )
        completion = await self._provider.complete(messages)
        return self._build_result(
            raw_json=completion.content,
            input_chars=len(cleaned),
            model=completion.model,
            usage=completion.usage,
        )

    def analyze_sync(
        self,
        text: str,
        *,
        channel: Channel | str = Channel.OTHER,
        context: str | None = None,
    ) -> DetectionResult:
        """Synchronous convenience wrapper around `analyze()` for scripts and sync apps."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.analyze(text, channel=channel, context=context))
        raise RuntimeError(
            "analyze_sync() cannot be called inside an active asyncio event loop; "
            "await detector.analyze(...) instead."
        )

    async def analyze_batch(
        self,
        items: Sequence[DetectionRequest | str],
    ) -> list[BatchDetectionItem]:
        """Analyze multiple items concurrently, isolating per-item errors."""
        if len(items) > self.config.max_batch_size:
            raise ValueError(
                f"Batch size {len(items)} exceeds max_batch_size ({self.config.max_batch_size})."
            )

        semaphore = asyncio.Semaphore(self.config.batch_concurrency)

        async def _run_one(index: int, item: DetectionRequest | str) -> BatchDetectionItem:
            req = (
                item
                if isinstance(item, DetectionRequest)
                else DetectionRequest(text=item)
            )
            async with semaphore:
                try:
                    result = await self.analyze(
                        req.text, channel=req.channel, context=req.context
                    )
                    return BatchDetectionItem(index=index, ok=True, result=result)
                except DeScamError as exc:
                    return BatchDetectionItem(
                        index=index,
                        ok=False,
                        error=str(exc),
                        error_code=exc.code,
                    )

        tasks = [_run_one(idx, item) for idx, item in enumerate(items)]
        return list(await asyncio.gather(*tasks))

    def _build_result(
        self,
        *,
        raw_json: str,
        input_chars: int,
        model: str,
        usage: Any,
    ) -> DetectionResult:
        parsed = _extract_json_object(raw_json)

        risk_score = _clamp_float(parsed.get("risk_score"), field_name="risk_score")
        confidence = _clamp_float(
            parsed.get("confidence", 0.75), field_name="confidence"
        )
        category = _parse_category(parsed.get("category"), risk_score=risk_score)
        red_flags = _parse_red_flags(parsed.get("red_flags"))
        summary = str(parsed.get("summary") or "").strip()
        if not summary:
            summary = "Automated scam risk assessment completed."

        verdict, is_scam, action = self._classify_score(risk_score)
        if not is_scam and verdict == "safe" and category != ScamCategory.NONE:
            # Keep safe results consistent when the score is strictly benign.
            if risk_score <= 0.2:
                category = ScamCategory.NONE

        return DetectionResult(
            is_scam=is_scam,
            verdict=verdict,
            risk_score=round(risk_score, 4),
            confidence=round(confidence, 4),
            category=category,
            red_flags=red_flags,
            summary=summary,
            recommended_action=action,
            input_chars=input_chars,
            model=model,
            usage=usage,
        )

    def _classify_score(
        self, risk_score: float
    ) -> tuple[Verdict, bool, RecommendedAction]:
        if risk_score >= self.config.scam_threshold:
            return "scam", True, "block"
        if risk_score >= self.config.suspicious_threshold:
            return "suspicious", False, "warn"
        return "safe", False, "allow"


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    candidates = [text]

    fenced = _FENCE_RE.search(text)
    if fenced:
        candidates.insert(0, fenced.group(1))

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])

    for candidate in candidates:
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue

    raise ProviderResponseError(
        f"LLM returned unparseable JSON payload: {text[:200]!r}"
    )


def _clamp_float(value: Any, *, field_name: str) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ProviderResponseError(
            f"LLM response field '{field_name}' must be numeric, got {value!r}."
        ) from exc
    if num != num:  # NaN check
        raise ProviderResponseError(f"LLM response field '{field_name}' was NaN.")
    return max(0.0, min(1.0, num))


def _parse_category(raw_category: Any, *, risk_score: float) -> ScamCategory:
    if isinstance(raw_category, str):
        normalized = raw_category.strip().lower().replace("-", "_").replace(" ", "_")
        try:
            return ScamCategory(normalized)
        except ValueError:
            pass
    return ScamCategory.NONE if risk_score < 0.35 else ScamCategory.OTHER


def _parse_red_flags(raw_flags: Any) -> list[str]:
    if not isinstance(raw_flags, list):
        return []
    flags: list[str] = []
    for item in raw_flags:
        text = str(item).strip()
        if text:
            flags.append(text)
    return flags[:10]
