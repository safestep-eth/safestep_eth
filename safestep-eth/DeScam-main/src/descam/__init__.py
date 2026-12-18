"""DeScam: clean, reusable LLM-powered scam detection library and API."""

from descam.api import app, create_app, create_router, register_exception_handlers
from descam.config import DEFAULT_NIM_BASE_URL, DEFAULT_NIM_MODEL, DetectorConfig
from descam.detector import ScamDetector
from descam.exceptions import (
    ConfigurationError,
    DeScamError,
    InputTooLongError,
    InputTooShortError,
    InputValidationError,
    ProviderError,
    ProviderRateLimitError,
    ProviderResponseError,
)
from descam.models import (
    BatchDetectionItem,
    BatchDetectionRequest,
    BatchDetectionResponse,
    Channel,
    DetectionRequest,
    DetectionResult,
    ErrorResponse,
    HealthResponse,
    ScamCategory,
    TokenUsage,
)
from descam.provider import LLMProvider, OpenAICompatibleProvider, ProviderCompletion

__all__ = [
    "BatchDetectionItem",
    "BatchDetectionRequest",
    "BatchDetectionResponse",
    "Channel",
    "ConfigurationError",
    "DEFAULT_NIM_BASE_URL",
    "DEFAULT_NIM_MODEL",
    "DeScamError",
    "DetectionRequest",
    "DetectionResult",
    "DetectorConfig",
    "ErrorResponse",
    "HealthResponse",
    "InputTooLongError",
    "InputTooShortError",
    "InputValidationError",
    "LLMProvider",
    "OpenAICompatibleProvider",
    "ProviderCompletion",
    "ProviderError",
    "ProviderRateLimitError",
    "ProviderResponseError",
    "ScamCategory",
    "ScamDetector",
    "TokenUsage",
    "app",
    "create_app",
    "create_router",
    "register_exception_handlers",
]
