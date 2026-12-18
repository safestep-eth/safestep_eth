"""FastAPI HTTP API and mountable router for DeScam."""

from __future__ import annotations

from contextlib import asynccontextmanager
from fastapi import APIRouter, Depends, FastAPI, Request
from fastapi.responses import JSONResponse

from descam.config import DetectorConfig
from descam.detector import ScamDetector
from descam.exceptions import (
    ConfigurationError,
    DeScamError,
    InputTooLongError,
    InputTooShortError,
    ProviderError,
    ProviderRateLimitError,
)
from descam.models import (
    BatchDetectionRequest,
    BatchDetectionResponse,
    DetectionRequest,
    DetectionResult,
    ErrorResponse,
    HealthResponse,
)


def create_router(detector: ScamDetector | None = None) -> APIRouter:
    """Create a reusable FastAPI router that can be mounted into any existing app."""
    router = APIRouter(tags=["scam-detection"])

    def _get_detector(request: Request) -> ScamDetector:
        if detector is not None:
            return detector
        app_detector: ScamDetector | None = getattr(request.app.state, "detector", None)
        if app_detector is None:
            app_detector = ScamDetector.from_env()
            request.app.state.detector = app_detector
        return app_detector

    @router.get("/health", response_model=HealthResponse)
    async def health(det: ScamDetector = Depends(_get_detector)) -> HealthResponse:
        configured = det.config.has_api_key
        return HealthResponse(
            status="ok" if configured else "degraded",
            configured=configured,
            provider_base_url=det.config.base_url,
            model=det.config.model,
            min_chars=det.config.min_chars,
            max_chars=det.config.max_chars,
            scam_threshold=det.config.scam_threshold,
        )

    @router.post(
        "/v1/detect",
        response_model=DetectionResult,
        responses={
            422: {"model": ErrorResponse},
            429: {"model": ErrorResponse},
            502: {"model": ErrorResponse},
            503: {"model": ErrorResponse},
        },
    )
    async def detect_scam(
        payload: DetectionRequest,
        det: ScamDetector = Depends(_get_detector),
    ) -> DetectionResult:
        return await det.analyze(
            payload.text,
            channel=payload.channel,
            context=payload.context,
        )

    @router.post(
        "/v1/detect/batch",
        response_model=BatchDetectionResponse,
        responses={
            422: {"model": ErrorResponse},
            503: {"model": ErrorResponse},
        },
    )
    async def detect_scam_batch(
        payload: BatchDetectionRequest,
        det: ScamDetector = Depends(_get_detector),
    ) -> BatchDetectionResponse:
        if len(payload.items) > det.config.max_batch_size:
            return JSONResponse(
                status_code=422,
                content=ErrorResponse(
                    code="BATCH_TOO_LARGE",
                    error=(
                        f"Batch size {len(payload.items)} exceeds maximum "
                        f"allowed ({det.config.max_batch_size})."
                    ),
                    details={
                        "max_batch_size": det.config.max_batch_size,
                        "actual_batch_size": len(payload.items),
                    },
                ).model_dump(),
            )  # type: ignore[return-value]

        results = await det.analyze_batch(payload.items)
        succeeded = sum(1 for item in results if item.ok)
        return BatchDetectionResponse(
            total=len(results),
            succeeded=succeeded,
            failed=len(results) - succeeded,
            results=results,
        )

    return router


def register_exception_handlers(app: FastAPI) -> None:
    """Register clean JSON error handlers for DeScam exceptions on a FastAPI app."""

    @app.exception_handler(InputTooShortError)
    async def _handle_too_short(_: Request, exc: InputTooShortError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content=ErrorResponse(
                code=exc.code,
                error=str(exc),
                details={"min_chars": exc.min_chars, "actual_chars": exc.actual_chars},
            ).model_dump(),
        )

    @app.exception_handler(InputTooLongError)
    async def _handle_too_long(_: Request, exc: InputTooLongError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content=ErrorResponse(
                code=exc.code,
                error=str(exc),
                details={"max_chars": exc.max_chars, "actual_chars": exc.actual_chars},
            ).model_dump(),
        )

    @app.exception_handler(ConfigurationError)
    async def _handle_config(_: Request, exc: ConfigurationError) -> JSONResponse:
        return JSONResponse(
            status_code=503,
            content=ErrorResponse(code=exc.code, error=str(exc)).model_dump(),
        )

    @app.exception_handler(ProviderRateLimitError)
    async def _handle_rate_limit(
        _: Request, exc: ProviderRateLimitError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=429,
            content=ErrorResponse(code=exc.code, error=str(exc)).model_dump(),
        )

    @app.exception_handler(ProviderError)
    async def _handle_provider_error(_: Request, exc: ProviderError) -> JSONResponse:
        return JSONResponse(
            status_code=502,
            content=ErrorResponse(code=exc.code, error=str(exc)).model_dump(),
        )

    @app.exception_handler(DeScamError)
    async def _handle_generic_error(_: Request, exc: DeScamError) -> JSONResponse:
        return JSONResponse(
            status_code=400,
            content=ErrorResponse(code=exc.code, error=str(exc)).model_dump(),
        )


def create_app(
    config: DetectorConfig | None = None,
    *,
    detector: ScamDetector | None = None,
) -> FastAPI:
    """Create a standalone FastAPI application for DeScam."""
    owns_detector = detector is None
    active_detector = detector or ScamDetector(config=config)

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        fastapi_app.state.detector = active_detector
        try:
            yield
        finally:
            if owns_detector:
                await active_detector.aclose()

    fastapi_app = FastAPI(
        title="DeScam API",
        version="0.1.0",
        description=(
            "Clean, reusable LLM-powered scam detection REST API "
            "(NVIDIA NIM / OpenAI-compatible)."
        ),
        lifespan=lifespan,
    )
    fastapi_app.state.detector = active_detector
    register_exception_handlers(fastapi_app)
    fastapi_app.include_router(create_router(detector=detector))
    return fastapi_app


app = create_app()
