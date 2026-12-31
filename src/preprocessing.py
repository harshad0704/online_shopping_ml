"""
Preprocessing module for the Online Shoppers Purchasing Intention dataset.

Key design goals:
1. Prevent all forms of data leakage (split before fitting any transformer or resampling).
2. Treat integer-coded nominal IDs (OperatingSystems, Browser, Region, TrafficType)
   as categorical features, not continuous numbers.
3. Expose a clean, reusable ColumnTransformer so future FastAPI inference uses
   the exact same transformations as training.
4. Preserve readable feature names via get_feature_names_out() for feature
   importance plots and Milestone 2 SHAP explanations.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Reproducibility and project paths
RANDOM_STATE: int = 42
TEST_SIZE: float = 0.20

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATASET_PATH: Path = PROJECT_ROOT / "dataset" / "online_shoppers_intention.csv"

TARGET_COL: str = "Revenue"

# Continuous / count numerical features
NUMERIC_FEATURES: list[str] = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay",
]

# Nominal / boolean categorical features
# OperatingSystems, Browser, Region, and TrafficType are numeric codes in the CSV,
# so they MUST be treated as categorical rather than ordered numbers.
CATEGORICAL_FEATURES: list[str] = [
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
    "Weekend",
]

ID_CODED_CATEGORICALS: list[str] = [
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
]

ALL_FEATURES: list[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def _normalize_bool_token(value: Any) -> str:
    """
    Normalize boolean-like values to canonical 'True' or 'False' string tokens.

    Supported inputs:
      - Missing values (None, NaN, pd.NA) -> np.nan (imputed later by SimpleImputer)
      - Python/NumPy booleans: True/False -> 'True'/'False'
      - Numeric binary flags: 1, 1.0 -> 'True'; 0, 0.0 -> 'False'
      - Case-insensitive strings: 'true', 'false', '1', '0', '1.0', '0.0', 'yes', 'no'

    Raises ValueError for invalid non-missing values (e.g. 'maybe', 2, 0.5).
    """
    if pd.isna(value):
        return np.nan  # type: ignore[return-value]
    if isinstance(value, (bool, np.bool_)):
        return "True" if bool(value) else "False"
    if isinstance(value, (int, float, np.integer, np.floating)):
        numeric = float(value)
        if numeric == 1.0:
            return "True"
        if numeric == 0.0:
            return "False"
        raise ValueError(f"Invalid boolean value: {value!r} (expected 0, 1, True, or False)")
    text = str(value).strip().lower()
    if text in {"true", "1", "1.0", "yes"}:
        return "True"
    if text in {"false", "0", "0.0", "no"}:
        return "False"
    raise ValueError(f"Invalid boolean value: {value!r} (expected True/False, 0/1, or yes/no)")


def _normalize_id_token(value: Any) -> str:
    """Normalize integer-coded IDs (e.g. 2, 2.0, '2') to clean string tokens ('2')."""
    if pd.isna(value):
        return np.nan  # type: ignore[return-value]
    try:
        numeric = float(value)
        if numeric.is_integer():
            return str(int(numeric))
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def load_dataset(path: Path | str = DATASET_PATH) -> pd.DataFrame:
    """Load the raw UCI Online Shoppers Purchasing Intention CSV."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {csv_path}. "
            "Please download the UCI Online Shoppers Purchasing Intention dataset (ID 468)."
        )
    return pd.read_csv(csv_path)


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Validate and normalize input feature columns and data types.

    Used identically during training and single-session inference (e.g. FastAPI)
    so that categories like OperatingSystems=2 or Weekend=True always match
    the string categories seen by OneHotEncoder during fit().
    """
    missing_cols = [col for col in ALL_FEATURES if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required input columns: {missing_cols}")

    features = df[ALL_FEATURES].copy()

    # Ensure numeric columns are numeric floats (invalid entries become NaN -> imputed)
    for col in NUMERIC_FEATURES:
        features[col] = pd.to_numeric(features[col], errors="coerce").astype(float)

    # Convert integer-coded categoricals to clean string tokens using object dtype
    # so scikit-learn's SimpleImputer and OneHotEncoder handle NaNs reliably.
    for col in ID_CODED_CATEGORICALS:
        features[col] = features[col].map(_normalize_id_token).astype(object)

    # Standardize Weekend to 'True' / 'False' strings
    features["Weekend"] = features["Weekend"].map(_normalize_bool_token).astype(object)

    # Clean string categoricals while preserving missing values as NaN
    for col in ["Month", "VisitorType"]:
        features[col] = (
            features[col]
            .map(lambda v: np.nan if pd.isna(v) else str(v).strip())
            .astype(object)
        )

    return features


def encode_target(series: pd.Series) -> pd.Series:
    """Convert the binary Revenue column (bool or 'TRUE'/'FALSE') to int (0/1)."""
    if pd.api.types.is_bool_dtype(series):
        return series.astype(int)
    normalized = series.map(_normalize_bool_token)
    if normalized.isna().any():
        raise ValueError("Target column contains missing or invalid values.")
    mapping = {"False": 0, "True": 1}
    encoded = normalized.map(mapping)
    if encoded.isna().any():
        bad_vals = sorted(set(normalized[encoded.isna()]))
        raise ValueError(f"Unexpected values in target column: {bad_vals}")
    return encoded.astype(int)


def build_preprocessor() -> ColumnTransformer:
    """
    Create an unfitted ColumnTransformer for numeric and categorical features.

    Numeric pipeline:
      - SimpleImputer(strategy="median"): robust to skewed distributions & future missing values.
      - StandardScaler(): standardizes scale for Logistic Regression and Neural Network (MLP).

    Categorical pipeline:
      - SimpleImputer(strategy="most_frequent"): handles any missing values in future API inputs.
      - OneHotEncoder(handle_unknown="ignore", sparse_output=False): safe for unseen categories
        and outputs a dense matrix compatible with tree models, MLP, and SHAP.

    Note: verbose_feature_names_out=False produces clean names like 'PageValues' or 'Month_Nov'.
    """
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def split_dataset(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    drop_duplicates: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, dict[str, Any]]:
    """
    Deduplicate (optional), normalize feature types, and perform stratified train/test split.

    Splitting happens strictly BEFORE fitting any imputer, scaler, encoder, or SMOTE.
    """
    working_df = df.copy()
    duplicate_count = int(working_df.duplicated().sum())

    if drop_duplicates and duplicate_count > 0:
        working_df = working_df.drop_duplicates().reset_index(drop=True)

    X = prepare_features(working_df)
    y = encode_target(working_df[TARGET_COL])

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    split_meta = {
        "raw_rows": int(len(df)),
        "duplicate_rows_found": duplicate_count,
        "duplicates_dropped": bool(drop_duplicates),
        "rows_used": int(len(working_df)),
        "test_size": float(test_size),
        "random_state": int(random_state),
        "stratified": True,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
    }
    return X_train, X_test, y_train, y_test, split_meta


def get_class_distribution(y: pd.Series) -> dict[str, Any]:
    """Return class counts and percentages for a binary target series (0/1)."""
    counts = y.value_counts().sort_index()
    total = int(len(y))
    false_count = int(counts.get(0, 0))
    true_count = int(counts.get(1, 0))
    return {
        "total": total,
        "false_count": false_count,
        "true_count": true_count,
        "false_pct": round((false_count / total) * 100, 2) if total else 0.0,
        "true_pct": round((true_count / total) * 100, 2) if total else 0.0,
    }


def predict_single_session(
    session: dict[str, Any],
    model: Any,
    preprocessor: ColumnTransformer | None = None,
    threshold: float = 0.5,
    is_keras: bool = False,
) -> dict[str, Any]:
    """
    Run inference on a single shopping session dict using the exact training preprocessing.

    Parameters
    ----------
    session:
        Dictionary containing the 17 raw input features.
    model:
        Either a fitted sklearn Pipeline (when preprocessor=None), a fitted estimator
        paired with `preprocessor`, or a loaded Keras model (`is_keras=True`).
    preprocessor:
        Fitted ColumnTransformer to apply before calling `model` (required for Keras).
    threshold:
        Probability threshold to classify a session as Revenue=True.
    is_keras:
        Set True when `model` is a TensorFlow/Keras neural network.
    """
    sample_df = prepare_features(pd.DataFrame([session]))

    if preprocessor is not None:
        X_input = preprocessor.transform(sample_df)
    else:
        X_input = sample_df

    if is_keras:
        probability = float(model.predict(X_input, verbose=0).ravel()[0])
    else:
        probability = float(model.predict_proba(X_input)[0, 1])

    predicted_class = int(probability >= threshold)
    return {
        "predicted_revenue": bool(predicted_class),
        "predicted_class": predicted_class,
        "purchase_probability": round(probability, 4),
        "threshold": float(threshold),
    }
