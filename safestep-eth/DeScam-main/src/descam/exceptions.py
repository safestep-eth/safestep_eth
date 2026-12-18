"""Typed exceptions for the DeScam library and API."""

from __future__ import annotations


class DeScamError(Exception):
    """Base exception for all DeScam errors."""

    code: str = "DESCAM_ERROR"


class ConfigurationError(DeScamError):
    """Raised when required detector configuration (such as an API key) is missing."""

    code: str = "CONFIGURATION_ERROR"


class InputValidationError(DeScamError, ValueError):
    """Base exception for invalid input text."""

    code: str = "INPUT_VALIDATION_ERROR"


class InputTooShortError(InputValidationError):
    """Raised when trimmed input text has fewer characters than min_chars."""

    code: str = "INPUT_TOO_SHORT"

    def __init__(self, actual_chars: int, min_chars: int) -> None:
        self.actual_chars = actual_chars
        self.min_chars = min_chars
        super().__init__(
            f"Input text is too short ({actual_chars} chars after trimming); "
            f"minimum required is {min_chars} characters."
        )


class InputTooLongError(InputValidationError):
    """Raised when trimmed input text exceeds max_chars."""

    code: str = "INPUT_TOO_LONG"

    def __init__(self, actual_chars: int, max_chars: int) -> None:
        self.actual_chars = actual_chars
        self.max_chars = max_chars
        super().__init__(
            f"Input text is too long ({actual_chars} chars after trimming); "
            f"maximum allowed is {max_chars} characters."
        )


class ProviderError(DeScamError):
    """Raised when the upstream LLM provider request fails."""

    code: str = "PROVIDER_ERROR"

    def __init__(self, message: str, status_code: int | None = None) -> None:
        self.status_code = status_code
        super().__init__(message)


class ProviderRateLimitError(ProviderError):
    """Raised when the upstream LLM provider returns HTTP 429 after retries."""

    code: str = "PROVIDER_RATE_LIMIT"


class ProviderResponseError(ProviderError):
    """Raised when the upstream LLM returns malformed or unparseable JSON."""

    code: str = "PROVIDER_RESPONSE_ERROR"
