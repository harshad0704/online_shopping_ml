"""
Configuration settings for the FastAPI backend (Milestone 2 — Phase 1).

Uses environment variables with safe local-development defaults so CORS origins
and artifact paths can be overridden without changing application code.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

DEFAULT_ALLOWED_ORIGINS: list[str] = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
]


def _parse_allowed_origins() -> list[str]:
    """Read comma-separated CORS origins from ALLOWED_ORIGINS env var if provided."""
    raw = os.getenv("ALLOWED_ORIGINS", "").strip()
    if not raw:
        return list(DEFAULT_ALLOWED_ORIGINS)
    origins = [origin.strip() for origin in raw.split(",") if origin.strip()]
    # Never allow wildcard origins in this API configuration
    return [origin for origin in origins if origin != "*"] or list(DEFAULT_ALLOWED_ORIGINS)


@dataclass(frozen=True)
class APISettings:
    """Immutable runtime settings for the API server."""

    app_title: str = "Online Shoppers Purchasing Intention API"
    app_version: str = "1.0.0"
    app_description: str = (
        "Predicts whether a submitted online shopping session results in a purchase "
        "(Revenue=True) or not (Revenue=False) using the trained Milestone 1 Random Forest model. "
        "Note: Predictions are computed from user-submitted session features, "
        "not from a real-time e-commerce integration."
    )

    # Artifact paths (internal only — never returned in HTTP responses)
    preprocessor_path: Path = PROJECT_ROOT / "models" / "best_ml_preprocessor.joblib"
    estimator_path: Path = PROJECT_ROOT / "models" / "best_ml_estimator.joblib"
    feature_metadata_path: Path = PROJECT_ROOT / "models" / "feature_metadata.json"
    metrics_path: Path = PROJECT_ROOT / "outputs" / "metrics.json"
    mlp_config_path: Path = PROJECT_ROOT / "models" / "mlp_config.json"

    # Separate MLP threshold metadata for later frontend comparison (do NOT mix with RF!)
    mlp_baseline_threshold: float = 0.50
    mlp_validation_selected_threshold: float = 0.65

    allowed_origins: list[str] = field(default_factory=_parse_allowed_origins)


def get_settings() -> APISettings:
    """Build API settings from current environment."""
    return APISettings()
