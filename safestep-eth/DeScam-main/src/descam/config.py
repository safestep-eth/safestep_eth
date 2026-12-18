"""Configuration for DeScam."""

from __future__ import annotations

import os
from pydantic import AliasChoices, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_NIM_BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_NIM_MODEL = "nvidia/nemotron-3.5-bolt-e4b"


class DetectorConfig(BaseSettings):
    """Configuration for `ScamDetector` and the HTTP API.

    Reads from environment variables prefixed with `DESCAM_` (and also accepts
    `NVIDIA_API_KEY` for `api_key`). Can also be instantiated directly in Python
    code when embedding `ScamDetector` into another application.
    """

    model_config = SettingsConfigDict(
        env_prefix="DESCAM_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("DESCAM_API_KEY", "NVIDIA_API_KEY", "api_key"),
        description="API key for NVIDIA NIM or another OpenAI-compatible endpoint.",
    )
    base_url: str = Field(
        default=DEFAULT_NIM_BASE_URL,
        description="OpenAI-compatible base URL (defaults to NVIDIA NIM).",
    )
    model: str = Field(
        default=DEFAULT_NIM_MODEL,
        description="Model ID to use for scam classification.",
    )
    min_chars: int = Field(
        default=15,
        ge=1,
        le=1000,
        description="Minimum trimmed character count required to run detection.",
    )
    max_chars: int = Field(
        default=8000,
        ge=1,
        le=100_000,
        description="Maximum trimmed character count accepted per message.",
    )
    scam_threshold: float = Field(
        default=0.65,
        ge=0.0,
        le=1.0,
        description="Risk score at or above which `is_scam` is set to True.",
    )
    suspicious_threshold: float = Field(
        default=0.35,
        ge=0.0,
        le=1.0,
        description="Risk score at or above which `verdict` is at least 'suspicious'.",
    )
    temperature: float = Field(default=0.0, ge=0.0, le=1.0)
    max_tokens: int = Field(default=1024, ge=128, le=8192)
    timeout_seconds: float = Field(default=30.0, gt=0.0, le=180.0)
    max_retries: int = Field(default=2, ge=0, le=5)
    max_batch_size: int = Field(default=20, ge=1, le=100)
    batch_concurrency: int = Field(default=5, ge=1, le=20)

    @field_validator("base_url")
    @classmethod
    def _normalize_base_url(cls, value: str) -> str:
        return value.strip().rstrip("/")

    @field_validator("max_chars")
    @classmethod
    def _validate_char_bounds(cls, value: int, info) -> int:
        min_chars = info.data.get("min_chars", 15)
        if value < min_chars:
            raise ValueError("max_chars must be greater than or equal to min_chars")
        return value

    @field_validator("suspicious_threshold")
    @classmethod
    def _validate_thresholds(cls, value: float, info) -> float:
        # Store as-is; checked against scam_threshold at model level if needed.
        return value

    @property
    def has_api_key(self) -> bool:
        return bool(self.api_key and self.api_key.get_secret_value().strip())

    def resolve_api_key(self) -> str | None:
        if self.api_key:
            secret = self.api_key.get_secret_value().strip()
            if secret:
                return secret
        env_fallback = os.getenv("NVIDIA_API_KEY", "").strip()
        return env_fallback or None
