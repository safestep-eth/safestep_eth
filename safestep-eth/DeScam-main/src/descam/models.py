"""Pydantic request, response, and domain schemas for DeScam."""

from __future__ import annotations

from enum import Enum
from typing import Literal
from pydantic import BaseModel, Field

DEFAULT_DISCLAIMER = (
    "Automated LLM assessment is probabilistic and does not detect all scams "
    "or guarantee safety. Use alongside URL checks, heuristics, and human judgment."
)


class ScamCategory(str, Enum):
    NONE = "none"
    PHISHING = "phishing"
    FINANCIAL_FRAUD = "financial_fraud"
    CRYPTO_SCAM = "crypto_scam"
    IMPERSONATION = "impersonation"
    ROMANCE_SCAM = "romance_scam"
    TECH_SUPPORT = "tech_support"
    JOB_SCAM = "job_scam"
    MARKETPLACE_FRAUD = "marketplace_fraud"
    URGENCY_EXTORTION = "urgency_extortion"
    MALWARE_LINK = "malware_link"
    OTHER = "other"


class Channel(str, Enum):
    SMS = "sms"
    EMAIL = "email"
    CHAT = "chat"
    WEB = "web"
    SOCIAL = "social"
    OTHER = "other"


Verdict = Literal["scam", "suspicious", "safe"]
RecommendedAction = Literal["block", "warn", "allow"]


class TokenUsage(BaseModel):
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


class DetectionRequest(BaseModel):
    """HTTP request payload for single-message scam detection."""

    text: str = Field(
        ...,
        description="Message text to inspect (trimmed length must satisfy min_chars..max_chars).",
    )
    channel: Channel = Field(
        default=Channel.OTHER,
        description="Originating communication channel to help disambiguate context.",
    )
    context: str | None = Field(
        default=None,
        max_length=1000,
        description="Optional surrounding context (e.g., 'unknown sender on WhatsApp').",
    )


class DetectionResult(BaseModel):
    """Structured scam detection result returned by both Python API and REST API."""

    is_scam: bool = Field(..., description="True when risk_score >= scam_threshold.")
    verdict: Verdict = Field(..., description="One of: scam, suspicious, safe.")
    risk_score: float = Field(
        ..., ge=0.0, le=1.0, description="Estimated scam risk from 0.0 (safe) to 1.0 (scam)."
    )
    confidence: float = Field(
        ..., ge=0.0, le=1.0, description="Model certainty in the classification (0.0 to 1.0)."
    )
    category: ScamCategory = Field(
        default=ScamCategory.NONE,
        description="Primary scam taxonomy label, or 'none' when safe.",
    )
    red_flags: list[str] = Field(
        default_factory=list,
        description="Concrete suspicious signals identified in the text.",
    )
    summary: str = Field(..., description="Concise explanation of the assessment.")
    recommended_action: RecommendedAction = Field(
        ..., description="Suggested policy action: block, warn, or allow."
    )
    input_chars: int = Field(..., ge=0, description="Trimmed character count of analyzed text.")
    model: str = Field(..., description="Model ID that produced this result.")
    disclaimer: str = Field(default=DEFAULT_DISCLAIMER)
    usage: TokenUsage | None = Field(default=None)


class BatchDetectionRequest(BaseModel):
    items: list[DetectionRequest] = Field(..., min_length=1)


class BatchDetectionItem(BaseModel):
    index: int
    ok: bool
    result: DetectionResult | None = None
    error: str | None = None
    error_code: str | None = None


class BatchDetectionResponse(BaseModel):
    total: int
    succeeded: int
    failed: int
    results: list[BatchDetectionItem]


class ErrorResponse(BaseModel):
    code: str
    error: str
    details: dict[str, int | str] | None = None


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    configured: bool
    provider_base_url: str
    model: str
    min_chars: int
    max_chars: int
    scam_threshold: float
