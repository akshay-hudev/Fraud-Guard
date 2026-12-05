"""FastAPI application: provider scoring, SHAP explanations, model card and drift.

Run locally:  uvicorn backend.main:create_app --factory --port 8000
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import Annotated, Any

import numpy as np
from fastapi import APIRouter, Depends, FastAPI, File, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from starlette.concurrency import run_in_threadpool

from fraudguard import artifact
from fraudguard.drift import KS_ALPHA, PSI_MODERATE, PSI_SIGNIFICANT

from . import errors
from .config import Settings
from .errors import APIError
from .observability import Metrics, RequestContextMiddleware, configure_logging
from .schemas import (
    BatchResponse,
    BatchRow,
    DriftResponse,
    Explanation,
    FeatureDriftOut,
    Health,
    ModelCard,
    Readiness,
    ScoreRequest,
    ScoreResponse,
    TokenRequest,
    TokenResponse,
    WindowInfo,
)
from .security import Principal, RateLimiter, client_for_key, client_ip, enforce, issue_token, require_principal
from .service import ModelService, parse_feature_csv

logger = logging.getLogger("fraudguard.api")
DRIFT_RULE = f"drifted if PSI >= {PSI_SIGNIFICANT}, or PSI >= {PSI_MODERATE} and Bonferroni-adjusted KS p < {KS_ALPHA}"
_MULTIPART_OVERHEAD = 64 * 1024

router = APIRouter()


def get_settings(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


def get_service(request: Request) -> ModelService:
    service: ModelService | None = request.app.state.service
    if service is None:
        raise APIError(503, "model_unavailable", "Model is not loaded")
    return service


def rate_limited(bucket: str, setting: str) -> Callable[..., Principal]:
    def dependency(request: Request, principal: Annotated[Principal, Depends(require_principal)]) -> Principal:
        enforce(request, bucket, principal.client_id, getattr(request.app.state.settings, setting))
        return principal

    return dependency


def upload_guard(request: Request) -> None:
    """Reject oversized uploads from the Content-Length header before the body is read."""
    limit = request.app.state.settings.max_upload_bytes
    length = request.headers.get("content-length")
    if length is not None and length.isdigit() and int(length) > limit + _MULTIPART_OVERHEAD:
        raise APIError(413, "payload_too_large", f"Upload exceeds {limit} bytes")


async def read_upload(file: UploadFile, limit: int) -> bytes:
    chunks, size = [], 0
    while chunk := await file.read(64 * 1024):
        size += len(chunk)
        if size > limit:
            raise APIError(413, "payload_too_large", f"Upload exceeds {limit} bytes")
        chunks.append(chunk)
    return b"".join(chunks)


SettingsDep = Annotated[Settings, Depends(get_settings)]
ServiceDep = Annotated[ModelService, Depends(get_service)]
ScoreAuth = Annotated[Principal, Depends(rate_limited("score", "rate_limit_score_per_minute"))]
UploadAuth = Annotated[Principal, Depends(rate_limited("upload", "rate_limit_upload_per_minute"))]
CsvFile = Annotated[UploadFile, File(description="CSV with the feature columns; provider_id optional")]


@router.get("/health", response_model=Health, tags=["ops"], summary="Liveness")
def health() -> Health:
    return Health()


@router.get("/ready", response_model=Readiness, tags=["ops"], summary="Readiness: model loaded and verified")
def ready(request: Request, response: Response) -> Readiness:
    service: ModelService | None = request.app.state.service
    if service is None:
        response.status_code = 503
        return Readiness(status="not_ready", detail="model not loaded")
    return Readiness(status="ready", model_version=service.version)


@router.post("/v1/auth/token", response_model=TokenResponse, tags=["auth"], summary="Exchange an API key for a JWT")
def token(body: TokenRequest, request: Request, settings: SettingsDep) -> TokenResponse:
    enforce(request, "token", client_ip(request), settings.rate_limit_token_per_minute)
    client = client_for_key(settings, body.api_key)
    if client is None:
        logger.warning("token request with unknown API key")
        raise APIError(401, "unauthorized", "Invalid API key")
    return TokenResponse(access_token=issue_token(settings, client), expires_in=settings.jwt_ttl_minutes * 60)


@router.get("/v1/model", response_model=ModelCard, tags=["model"], summary="Model card from the artifact metadata")
def model_card(_: ScoreAuth, service: ServiceDep) -> Any:
    return service.metadata


@router.post("/v1/score", response_model=ScoreResponse, tags=["scoring"], summary="Score one provider")
def score(body: ScoreRequest, principal: ScoreAuth, service: ServiceDep, request: Request) -> ScoreResponse:
    x = np.array([[getattr(body.features, f) for f in service.features]], dtype=float)
    value = float(service.score(x)[0])
    flagged = value >= service.threshold
    request.app.state.metrics.scored.labels("single", str(flagged).lower()).inc()
    logger.info("scored provider", extra={"client": principal.client_id, "score": round(value, 6), "flagged": flagged})
    return ScoreResponse(
        provider_id=body.provider_id,
        score=value,
        flagged=flagged,
        threshold=service.threshold,
        model_version=service.version,
        explanation=Explanation(**service.explain(x[0])) if body.explain else None,
    )


@router.post(
    "/v1/score/batch",
    response_model=BatchResponse,
    tags=["scoring"],
    summary="Score every provider in a CSV upload",
    dependencies=[Depends(upload_guard)],
)
async def score_batch(
    file: CsvFile, principal: UploadAuth, service: ServiceDep, settings: SettingsDep, request: Request
) -> BatchResponse:
    raw = await read_upload(file, settings.max_upload_bytes)
    frame, ignored = await run_in_threadpool(parse_feature_csv, raw, service.features, settings.max_batch_rows)
    scores = await run_in_threadpool(service.score, frame[service.features].to_numpy(float))
    flagged = scores >= service.threshold
    metrics = request.app.state.metrics
    metrics.scored.labels("batch", "true").inc(int(flagged.sum()))
    metrics.scored.labels("batch", "false").inc(int((~flagged).sum()))
    logger.info(
        "scored batch", extra={"client": principal.client_id, "rows": len(frame), "flagged": int(flagged.sum())}
    )
    ids = frame["provider_id"].tolist()
    return BatchResponse(
        model_version=service.version,
        threshold=service.threshold,
        n_rows=len(frame),
        n_flagged=int(flagged.sum()),
        ignored_columns=ignored,
        results=[
            BatchRow(row=i + 1, provider_id=ids[i], score=float(scores[i]), flagged=bool(flagged[i]))
            for i in range(len(frame))
        ],
    )


def _drift_response(service: ModelService, current: Any, source: str) -> DriftResponse:
    try:
        rows = service.drift(current)
    except ValueError as exc:
        raise APIError(422, "insufficient_data", str(exc)) from exc
    drifted = [r.feature for r in rows if r.drifted]
    logger.info("drift computed", extra={"source": source, "rows": len(current), "drifted_features": drifted})
    return DriftResponse(
        model_version=service.version,
        reference=WindowInfo(
            source=f"training split sample of artifact {service.version}", rows=service.drift_reference.n_rows
        ),
        current=WindowInfo(source=source, rows=len(current)),
        n_drifted=len(drifted),
        rule=DRIFT_RULE,
        features=[FeatureDriftOut(**asdict(r)) for r in rows],
    )


@router.get("/v1/drift", response_model=DriftResponse, tags=["monitoring"], summary="Drift of recent scoring traffic")
def drift_live(_: ScoreAuth, service: ServiceDep) -> DriftResponse:
    window = service.live_window()
    if len(window) < 30:
        raise APIError(
            409,
            "insufficient_data",
            f"Only {len(window)} providers scored since startup; at least 30 are needed",
        )
    return _drift_response(service, window, "most recent providers scored by this instance")


@router.post(
    "/v1/drift",
    response_model=DriftResponse,
    tags=["monitoring"],
    summary="Drift of an uploaded window",
    dependencies=[Depends(upload_guard)],
)
async def drift_upload(file: CsvFile, _: UploadAuth, service: ServiceDep, settings: SettingsDep) -> DriftResponse:
    raw = await read_upload(file, settings.max_upload_bytes)
    frame, _ignored = await run_in_threadpool(parse_feature_csv, raw, service.features, settings.max_batch_rows)
    return await run_in_threadpool(_drift_response, service, frame[service.features], "uploaded window")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()  # type: ignore[call-arg]  # values come from the environment
    configure_logging(settings.log_level)
    metrics = Metrics()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        try:
            loaded = artifact.load(settings.model_dir)
            app.state.service = ModelService(loaded, settings.drift_window_size)
            logger.info("model loaded", extra={"model_version": loaded.metadata.version})
        except Exception:
            logger.exception(
                "model failed to load; /ready will report not_ready", extra={"model_dir": str(settings.model_dir)}
            )
        yield

    app = FastAPI(
        title="FraudGuard API",
        version="1.0.0",
        summary="Provider-level healthcare fraud scoring with SHAP explanations and drift monitoring",
        lifespan=lifespan,
        redoc_url=None,
    )
    app.state.settings = settings
    app.state.service = None
    app.state.metrics = metrics
    app.state.rate_limiter = RateLimiter()
    errors.install(app)
    app.include_router(router)

    if settings.metrics_enabled:

        @app.get("/metrics", include_in_schema=False)
        def prometheus() -> Response:
            return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins,
            allow_methods=["GET", "POST"],
            allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
            expose_headers=["X-Request-ID", "Retry-After"],
            max_age=600,
        )
    app.add_middleware(RequestContextMiddleware, metrics=metrics)  # outermost: every response gets an ID
    return app
