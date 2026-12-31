"""
FastAPI application for Online Shoppers Purchasing Intention Prediction
(Milestone 2 — Phase 1: Backend Foundation).

Run locally:
    uvicorn api.main:app --reload
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.config import APISettings, get_settings
from api.schemas import (
    ExplanationResponse,
    HealthResponse,
    PredictionResponse,
    RootResponse,
    SessionInput,
)
from api.services import (
    ArtifactBundle,
    build_metrics_payload,
    build_stats_payload,
    explain_session,
    load_artifacts,
    predict_session,
)

logger = logging.getLogger(__name__)


def create_app(settings: APISettings | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Load Milestone 1 artifacts ONCE at application startup
        app.state.bundle = load_artifacts(cfg)
        yield

    app = FastAPI(
        title=cfg.app_title,
        version=cfg.app_version,
        description=cfg.app_description,
        lifespan=lifespan,
    )

    # Restrict CORS to configured frontend origins (no wildcard '*')
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type"],
    )

    def _get_bundle(request: Request) -> ArtifactBundle:
        bundle: ArtifactBundle | None = getattr(request.app.state, "bundle", None)
        if bundle is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Service artifacts have not been initialized.",
            )
        return bundle

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
        # Log internally; never leak paths or tracebacks to clients
        logger.exception("Unhandled API error: %s", type(exc).__name__)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "An internal error occurred while processing the request."},
        )

    @app.get("/", response_model=RootResponse, tags=["General"])
    async def root(request: Request) -> RootResponse:
        bundle = getattr(request.app.state, "bundle", None)
        primary_model = bundle.primary_model_name if bundle else None
        return RootResponse(
            service=cfg.app_title,
            version=cfg.app_version,
            description=cfg.app_description,
            prediction_mode="Submitted session features (offline batch/single-record inference)",
            primary_model=primary_model,
            endpoints={
                "root": "GET /",
                "health": "GET /health",
                "stats": "GET /api/stats",
                "metrics": "GET /api/metrics",
                "predict": "POST /api/predict",
                "explain": "POST /api/explain",
                "docs": "GET /docs",
            },
        )

    @app.get("/health", response_model=HealthResponse, tags=["General"])
    async def health(request: Request) -> JSONResponse:
        bundle = _get_bundle(request)
        is_healthy = bundle.artifacts_loaded and bundle.metrics_loaded
        payload = HealthResponse(
            status="healthy" if is_healthy else "degraded",
            artifacts_loaded=bundle.artifacts_loaded,
            metrics_loaded=bundle.metrics_loaded,
            mlp_config_loaded=bundle.mlp_config_loaded,
            primary_model=bundle.primary_model_name,
            threshold=bundle.primary_threshold,
            transformed_feature_count=bundle.transformed_feature_count,
            message=(
                "All required model artifacts and evaluation metrics are loaded."
                if is_healthy
                else "; ".join(bundle.load_issues) or "One or more required artifacts are unavailable."
            ),
        )
        return JSONResponse(
            status_code=status.HTTP_200_OK if is_healthy else status.HTTP_503_SERVICE_UNAVAILABLE,
            content=payload.model_dump(),
        )

    @app.get("/api/stats", tags=["Analytics"])
    async def get_stats(request: Request) -> dict:
        bundle = _get_bundle(request)
        if not bundle.metrics_loaded:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Dataset statistics are currently unavailable.",
            )
        return build_stats_payload(cfg, bundle)

    @app.get("/api/metrics", tags=["Analytics"])
    async def get_metrics(request: Request) -> dict:
        bundle = _get_bundle(request)
        if not bundle.metrics_loaded:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model evaluation metrics are currently unavailable.",
            )
        return build_metrics_payload(cfg, bundle)

    @app.post("/api/predict", response_model=PredictionResponse, tags=["Prediction"])
    async def predict(session: SessionInput, request: Request) -> PredictionResponse:
        bundle = _get_bundle(request)
        if not bundle.artifacts_loaded:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Prediction model artifacts are currently unavailable.",
            )
        result = predict_session(bundle, session.model_dump())
        return PredictionResponse(**result)

    @app.post("/api/explain", response_model=ExplanationResponse, tags=["Explainability"])
    async def explain(session: SessionInput, request: Request) -> ExplanationResponse:
        bundle = _get_bundle(request)
        if not bundle.artifacts_loaded:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Prediction model artifacts are currently unavailable.",
            )
        if not bundle.shap_available or bundle.shap_explainer is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=bundle.shap_error or "SHAP explanations are currently unavailable.",
            )
        try:
            result = explain_session(bundle, session.model_dump())
        except ValueError:
            logger.exception("Invalid SHAP explanation output.")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Could not generate a valid SHAP explanation for this session.",
            )
        return ExplanationResponse(**result)

    return app


app = create_app()
