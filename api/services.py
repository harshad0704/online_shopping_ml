"""
Artifact loading and inference service for the FastAPI backend.

Loads the verified Milestone 1 artifacts ONCE at startup and never exposes
internal filesystem paths or stack traces to API callers.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

import joblib
import pandas as pd

from api.config import APISettings
from api.explainability import create_tree_explainer, explain_transformed_sample
from src.preprocessing import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    predict_single_session,
    prepare_features,
)

logger = logging.getLogger(__name__)


@dataclass
class ArtifactBundle:
    """In-memory container holding loaded Milestone 1 artifacts and metadata."""

    preprocessor: Any | None = None
    estimator: Any | None = None
    feature_metadata: dict[str, Any] | None = None
    metrics: dict[str, Any] | None = None
    mlp_config: dict[str, Any] | None = None
    artifacts_loaded: bool = False
    metrics_loaded: bool = False
    mlp_config_loaded: bool = False
    shap_explainer: Any | None = None
    shap_available: bool = False
    shap_error: str | None = None
    load_issues: list[str] = field(default_factory=list)

    @property
    def primary_model_name(self) -> str | None:
        if not self.feature_metadata:
            return None
        return str(self.feature_metadata.get("best_traditional_ml_model"))

    @property
    def primary_threshold(self) -> float | None:
        if not self.feature_metadata:
            return None
        return float(self.feature_metadata.get("threshold", 0.5))

    @property
    def transformed_feature_count(self) -> int | None:
        if not self.feature_metadata:
            return None
        return int(self.feature_metadata.get("transformed_feature_count", 0))


def _validate_feature_metadata(metadata: dict[str, Any], preprocessor: Any, estimator: Any) -> None:
    """Ensure loaded metadata aligns with the loaded preprocessor and estimator."""
    required_keys = {
        "best_traditional_ml_model",
        "threshold",
        "raw_features",
        "categorical_features",
        "categorical_values",
        "transformed_feature_count",
        "transformed_feature_names",
    }
    missing = sorted(required_keys - set(metadata.keys()))
    if missing:
        raise ValueError(f"Feature metadata is missing required keys: {missing}")

    pre_names = list(preprocessor.get_feature_names_out())
    if pre_names != metadata["transformed_feature_names"]:
        raise ValueError("Preprocessor feature names do not match feature metadata.")

    if int(getattr(estimator, "n_features_in_", -1)) != len(pre_names):
        raise ValueError("Estimator input dimension does not match preprocessor output.")


def load_artifacts(settings: APISettings) -> ArtifactBundle:
    """Load all Milestone 1 artifacts safely without raising unhandled exceptions."""
    bundle = ArtifactBundle()

    # 1. Core inference artifacts (required for /api/predict)
    try:
        preprocessor = joblib.load(settings.preprocessor_path)
        estimator = joblib.load(settings.estimator_path)
        metadata = json.loads(settings.feature_metadata_path.read_text(encoding="utf-8"))
        _validate_feature_metadata(metadata, preprocessor, estimator)

        bundle.preprocessor = preprocessor
        bundle.estimator = estimator
        bundle.feature_metadata = metadata
        bundle.artifacts_loaded = True
    except Exception:
        logger.exception("Failed to load core ML inference artifacts.")
        bundle.load_issues.append("Core prediction artifacts could not be loaded.")

    # 2. Evaluation metrics (required for /api/stats and /api/metrics)
    try:
        metrics_data = json.loads(settings.metrics_path.read_text(encoding="utf-8"))
        for key in ("dataset_info", "split_info", "class_distribution", "models"):
            if key not in metrics_data:
                raise ValueError(f"Missing required metrics key: {key}")
        bundle.metrics = metrics_data
        bundle.metrics_loaded = True
    except Exception:
        logger.exception("Failed to load evaluation metrics JSON.")
        bundle.load_issues.append("Evaluation metrics could not be loaded.")

    # 3. Separate MLP configuration (informational only; never alters RF predictions)
    try:
        bundle.mlp_config = json.loads(settings.mlp_config_path.read_text(encoding="utf-8"))
        bundle.mlp_config_loaded = True
    except Exception:
        logger.exception("Failed to load MLP configuration JSON.")
        bundle.load_issues.append("MLP configuration metadata could not be loaded.")

    # 4. Optional SHAP TreeExplainer (isolated so failure never breaks /api/predict)
    if bundle.artifacts_loaded and bundle.estimator is not None:
        try:
            bundle.shap_explainer = create_tree_explainer(bundle.estimator)
            bundle.shap_available = True
        except Exception:
            logger.exception("Failed to initialize SHAP TreeExplainer.")
            bundle.shap_available = False
            bundle.shap_error = "SHAP explainer could not be initialized."

    return bundle


def predict_session(bundle: ArtifactBundle, session_dict: dict[str, Any]) -> dict[str, Any]:
    """
    Run single-session prediction using the exact Milestone 1 preprocessing and estimator.
    """
    if not bundle.artifacts_loaded or bundle.preprocessor is None or bundle.estimator is None or bundle.feature_metadata is None:
        raise RuntimeError("Prediction artifacts are unavailable.")

    # Track explicit null fields that will be imputed by SimpleImputer
    missing_imputed = [col for col in ALL_FEATURES if session_dict.get(col) is None]

    # Track categorical values not observed in the training set (encoded as all-zeros)
    known_categories = bundle.feature_metadata.get("categorical_values", {})
    unseen_cats: list[str] = []
    for col in CATEGORICAL_FEATURES:
        val = session_dict.get(col)
        if val is not None:
            allowed = set(known_categories.get(col, []))
            if str(val) not in allowed:
                unseen_cats.append(col)

    threshold = float(bundle.feature_metadata.get("threshold", 0.5))
    result = predict_single_session(
        session=session_dict,
        model=bundle.estimator,
        preprocessor=bundle.preprocessor,
        threshold=threshold,
        is_keras=False,
    )

    predicted_revenue = bool(result["predicted_revenue"])
    return {
        "predicted_revenue": predicted_revenue,
        "predicted_label": "Revenue=True" if predicted_revenue else "Revenue=False",
        "predicted_class": int(result["predicted_class"]),
        "purchase_probability": float(result["purchase_probability"]),
        "threshold": float(result["threshold"]),
        "model_name": str(bundle.feature_metadata["best_traditional_ml_model"]),
        "unseen_categorical_features": unseen_cats,
        "missing_features_imputed": missing_imputed,
    }


def explain_session(bundle: ArtifactBundle, session_dict: dict[str, Any]) -> dict[str, Any]:
    """
    Generate prediction + SHAP positive-class (Revenue=True) local explanation
    for a single shopping session using the exact Milestone 1 preprocessing.
    """
    if not bundle.artifacts_loaded or bundle.preprocessor is None or bundle.estimator is None or bundle.feature_metadata is None:
        raise RuntimeError("Prediction artifacts are unavailable.")
    if not bundle.shap_available or bundle.shap_explainer is None:
        raise RuntimeError("SHAP explanations are currently unavailable.")

    prediction = predict_session(bundle, session_dict)
    feature_names = list(bundle.feature_metadata["transformed_feature_names"])
    expected_count = int(bundle.feature_metadata["transformed_feature_count"])

    sample_df = prepare_features(pd.DataFrame([session_dict]))
    transformed_row = bundle.preprocessor.transform(sample_df)

    shap_result = explain_transformed_sample(
        explainer=bundle.shap_explainer,
        transformed_row=transformed_row,
        feature_names=feature_names,
        estimator_classes=getattr(bundle.estimator, "classes_", None),
        expected_feature_count=expected_count,
    )

    return {
        **prediction,
        **shap_result,
    }


def build_mlp_threshold_info(settings: APISettings, bundle: ArtifactBundle) -> dict[str, Any]:
    """
    Return separate MLP threshold configuration for future frontend comparison.
    Does NOT modify the untouched test metrics or the primary Random Forest threshold.
    """
    model_name = "MLP Neural Network (Keras)"
    if bundle.mlp_config:
        model_name = str(bundle.mlp_config.get("model_name", model_name))

    return {
        "model_name": model_name,
        "baseline_threshold": settings.mlp_baseline_threshold,
        "validation_selected_threshold": settings.mlp_validation_selected_threshold,
        "selection_source": "Validation split (X_mlp_val) only — test set never used",
        "note": (
            "Reported metrics in outputs/metrics.json use the baseline 0.50 threshold. "
            "The validation-selected 0.65 threshold is provided separately for future comparison "
            "and is never mixed with the primary Random Forest threshold (0.50)."
        ),
    }


def build_stats_payload(settings: APISettings, bundle: ArtifactBundle) -> dict[str, Any]:
    """Build dataset statistics payload from existing verified outputs/metrics.json."""
    if not bundle.metrics_loaded or bundle.metrics is None:
        raise RuntimeError("Dataset statistics are unavailable.")

    return {
        "project": bundle.metrics.get("project"),
        "milestone": bundle.metrics.get("milestone"),
        "generated_at": bundle.metrics.get("generated_at"),
        "dataset_info": bundle.metrics["dataset_info"],
        "split_info": bundle.metrics["split_info"],
        "class_distribution": bundle.metrics["class_distribution"],
        "feature_importance_top15": bundle.metrics.get("feature_importance_top15", {}),
        "primary_model": bundle.primary_model_name,
        "mlp_threshold_config": build_mlp_threshold_info(settings, bundle),
    }


def build_metrics_payload(settings: APISettings, bundle: ArtifactBundle) -> dict[str, Any]:
    """Build model evaluation metrics payload preserving outputs/metrics.json verbatim."""
    if not bundle.metrics_loaded or bundle.metrics is None:
        raise RuntimeError("Model evaluation metrics are unavailable.")

    return {
        "generated_at": bundle.metrics.get("generated_at"),
        "models": bundle.metrics["models"],
        "best_traditional_ml_model": bundle.metrics.get("best_traditional_ml_model"),
        "best_overall_model": bundle.metrics.get("best_overall_model"),
        "mlp_training_summary": bundle.metrics.get("mlp_training_summary"),
        "mlp_threshold_config": build_mlp_threshold_info(settings, bundle),
        "selection_note": (
            "The deployed prediction artifact is best_traditional_ml_model (selected via 5-fold CV F1). "
            "best_overall_model reflects post-hoc ranking on the untouched test set for reporting only."
        ),
    }
