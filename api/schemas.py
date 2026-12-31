"""
Pydantic v2 request and response schemas for the FastAPI backend.

Strictly validates all 17 session input features while preserving Milestone 1
behavior for explicit nulls (imputed by SimpleImputer) and unseen categorical
codes (encoded to all-zeros by OneHotEncoder(handle_unknown="ignore")).
"""

from __future__ import annotations

import math
from typing import Any

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.preprocessing import _normalize_bool_token


class SessionInput(BaseModel):
    """Input payload containing all 17 features for a single shopping session."""

    model_config = ConfigDict(extra="forbid")

    # Numerical count features (required keys; explicit null permitted for imputation)
    Administrative: int | None = Field(..., ge=0, description="Number of administrative pages visited.")
    Administrative_Duration: float | None = Field(..., ge=0.0, description="Seconds spent on administrative pages.")
    Informational: int | None = Field(..., ge=0, description="Number of informational pages visited.")
    Informational_Duration: float | None = Field(..., ge=0.0, description="Seconds spent on informational pages.")
    ProductRelated: int | None = Field(..., ge=0, description="Number of product-related pages visited.")
    ProductRelated_Duration: float | None = Field(..., ge=0.0, description="Seconds spent on product-related pages.")

    # Behavioral metrics (dataset BounceRates/ExitRates span 0.0-0.2; mathematically [0, 1])
    BounceRates: float | None = Field(..., ge=0.0, le=1.0, description="Average bounce rate of visited pages (0.0 to 1.0).")
    ExitRates: float | None = Field(..., ge=0.0, le=1.0, description="Average exit rate of visited pages (0.0 to 1.0).")
    PageValues: float | None = Field(..., ge=0.0, description="Average historical page value before transaction.")
    SpecialDay: float | None = Field(..., ge=0.0, le=1.0, description="Closeness of session date to a special day (0.0 to 1.0).")

    # Categorical features
    Month: str | None = Field(..., description="Month of session (e.g. 'Feb', 'May', 'June', 'Nov').")
    OperatingSystems: int | str | None = Field(..., description="Categorical operating system ID code (positive integer).")
    Browser: int | str | None = Field(..., description="Categorical browser ID code (positive integer).")
    Region: int | str | None = Field(..., description="Categorical region ID code (positive integer).")
    TrafficType: int | str | None = Field(..., description="Categorical traffic source ID code (positive integer).")
    VisitorType: str | None = Field(..., description="Visitor category (e.g. 'New_Visitor', 'Returning_Visitor', 'Other').")
    Weekend: bool | int | float | str | None = Field(..., description="Whether the session occurred on a weekend.")

    @field_validator("Administrative", "Informational", "ProductRelated", mode="before")
    @classmethod
    def reject_bool_for_counts(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("Count features must be non-negative integers, not booleans.")
        return value

    @field_validator(
        "Administrative_Duration",
        "Informational_Duration",
        "ProductRelated_Duration",
        "BounceRates",
        "ExitRates",
        "PageValues",
        "SpecialDay",
        mode="before",
    )
    @classmethod
    def reject_bool_and_non_finite_floats(cls, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, bool):
            raise ValueError("Numeric features must be finite numbers, not booleans.")
        if isinstance(value, (int, float)) and not math.isfinite(float(value)):
            raise ValueError("Numeric features must be finite (no NaN or Infinity).")
        return value

    @field_validator("Month", "VisitorType", mode="before")
    @classmethod
    def validate_text_categoricals(cls, value: Any) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("Expected a non-empty string value.")
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Categorical string cannot be empty or whitespace.")
        return cleaned

    @field_validator("OperatingSystems", "Browser", "Region", "TrafficType", mode="before")
    @classmethod
    def validate_id_categoricals(cls, value: Any) -> str | None:
        if value is None:
            return None
        if isinstance(value, bool):
            raise ValueError("Categorical ID must be a positive integer code, not a boolean.")
        if isinstance(value, int):
            if value <= 0:
                raise ValueError("Categorical ID must be a positive integer code.")
            return str(value)
        if isinstance(value, float):
            if not math.isfinite(value) or not value.is_integer() or value <= 0:
                raise ValueError("Categorical ID must be a positive integer code.")
            return str(int(value))
        if isinstance(value, str):
            cleaned = value.strip()
            if not cleaned:
                raise ValueError("Categorical ID cannot be empty.")
            try:
                numeric = float(cleaned)
            except ValueError as exc:
                raise ValueError("Categorical ID must be a positive integer code.") from exc
            if not math.isfinite(numeric) or not numeric.is_integer() or numeric <= 0:
                raise ValueError("Categorical ID must be a positive integer code.")
            return str(int(numeric))
        raise ValueError("Categorical ID must be a positive integer code.")

    @field_validator("Weekend", mode="before")
    @classmethod
    def validate_weekend(cls, value: Any) -> str | None:
        if value is None:
            return None
        try:
            normalized = _normalize_bool_token(value)
        except ValueError as exc:
            raise ValueError(str(exc)) from exc
        if pd.isna(normalized):
            return None
        return normalized


class RootResponse(BaseModel):
    service: str
    version: str
    description: str
    prediction_mode: str
    primary_model: str | None
    endpoints: dict[str, str]


class HealthResponse(BaseModel):
    status: str
    artifacts_loaded: bool
    metrics_loaded: bool
    mlp_config_loaded: bool
    primary_model: str | None
    threshold: float | None
    transformed_feature_count: int | None
    message: str


class PredictionResponse(BaseModel):
    predicted_revenue: bool
    predicted_label: str
    predicted_class: int
    purchase_probability: float = Field(..., ge=0.0, le=1.0)
    threshold: float
    model_name: str
    unseen_categorical_features: list[str]
    missing_features_imputed: list[str]


class FeatureContribution(BaseModel):
    feature: str
    contribution: float


class ExplanationResponse(BaseModel):
    predicted_revenue: bool
    predicted_label: str
    predicted_class: int
    purchase_probability: float = Field(..., ge=0.0, le=1.0)
    threshold: float
    model_name: str
    positive_class: int
    base_value: float
    top_positive_contributions: list[FeatureContribution]
    top_negative_contributions: list[FeatureContribution]
    feature_contributions: list[FeatureContribution]
    unseen_categorical_features: list[str]
    missing_features_imputed: list[str]
    explanation_note: str
