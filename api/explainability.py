"""
SHAP local explainability helpers for the Milestone 1 Random Forest model.

Explicitly extracts contributions for the positive purchase class (Revenue=True, class 1)
and supports both list-based and NumPy array SHAP outputs while strictly validating
feature count (74), class dimension, and numerical finiteness.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

SHAP_DISCLAIMER: str = (
    "SHAP feature contributions describe how each transformed feature shifted this "
    "model's predicted purchase probability relative to the base value; they do not "
    "represent guaranteed real-world causal effects."
)


def resolve_positive_class_index(classes: Any, positive_label: int = 1) -> int:
    """Locate the index of the positive purchase class (1) in estimator.classes_."""
    if classes is None:
        raise ValueError("Estimator does not expose classes_; cannot verify positive class index.")
    class_list = [int(c) for c in np.asarray(classes).tolist()]
    if len(class_list) != 2 or positive_label not in class_list:
        raise ValueError(f"Expected binary classes containing {positive_label}, got {class_list}.")
    return class_list.index(positive_label)


def extract_positive_class_shap(
    raw_shap_values: Any,
    raw_expected_value: Any,
    expected_feature_count: int = 74,
    positive_class_index: int = 1,
) -> tuple[np.ndarray, float]:
    """
    Extract the 1D positive-class SHAP vector and scalar base value.

    Handles:
      1. List/tuple of per-class arrays: [class0_arr, class1_arr]
      2. 3D NumPy array: (n_samples, n_features, n_classes)
      3. 2D NumPy array: (n_samples, n_features) — single-output binary case only

    Raises ValueError on ambiguous shapes, wrong class counts, mismatched feature
    counts, or non-finite values (never silently picks the wrong class).
    """
    if positive_class_index not in (0, 1):
        raise ValueError(f"Unexpected positive_class_index: {positive_class_index}")

    # Support shap.Explanation objects cleanly if ever passed
    if hasattr(raw_shap_values, "values") and hasattr(raw_shap_values, "base_values"):
        raw_expected_value = raw_shap_values.base_values
        raw_shap_values = raw_shap_values.values

    # Case 1: List/tuple format (older SHAP versions returning [class0, class1])
    if isinstance(raw_shap_values, (list, tuple)):
        if len(raw_shap_values) != 2:
            raise ValueError(f"Expected 2 class arrays in SHAP list output, got {len(raw_shap_values)}.")
        class_arr = np.asarray(raw_shap_values[positive_class_index], dtype=float)
        if class_arr.ndim == 2:
            if class_arr.shape[0] != 1:
                raise ValueError(f"Expected single sample explanation, got batch size {class_arr.shape[0]}.")
            sv = class_arr[0]
        elif class_arr.ndim == 1:
            sv = class_arr
        else:
            raise ValueError(f"Unsupported SHAP class array shape: {class_arr.shape}.")

        ev_arr = np.asarray(raw_expected_value, dtype=float).ravel()
        if ev_arr.size != 2:
            raise ValueError(f"Expected 2 class base values for list output, got {ev_arr.size}.")
        base_value = float(ev_arr[positive_class_index])

    else:
        arr = np.asarray(raw_shap_values, dtype=float)

        # Case 2: 3D array (n_samples, n_features, n_classes) — modern SHAP 0.45+/0.54+
        if arr.ndim == 3:
            if arr.shape[0] != 1:
                raise ValueError(f"Expected single sample explanation, got batch size {arr.shape[0]}.")
            if arr.shape[2] != 2:
                raise ValueError(f"Expected 2 classes in SHAP output dimension, got {arr.shape[2]}.")
            sv = arr[0, :, positive_class_index]

            ev_arr = np.asarray(raw_expected_value, dtype=float).ravel()
            if ev_arr.size != 2:
                raise ValueError(f"Expected 2 class base values for 3D output, got {ev_arr.size}.")
            base_value = float(ev_arr[positive_class_index])

        # Case 3: 2D array (n_samples, n_features) — single positive-class output
        elif arr.ndim == 2:
            if arr.shape[0] != 1:
                raise ValueError(f"Expected single sample explanation, got batch size {arr.shape[0]}.")
            sv = arr[0]

            ev_arr = np.asarray(raw_expected_value, dtype=float).ravel()
            if ev_arr.size == 1:
                base_value = float(ev_arr[0])
            elif ev_arr.size == 2:
                base_value = float(ev_arr[positive_class_index])
            else:
                raise ValueError(f"Unexpected expected_value size {ev_arr.size} for 2D SHAP output.")

        else:
            raise ValueError(f"Unsupported SHAP output shape: {arr.shape}.")

    if sv.shape != (expected_feature_count,):
        raise ValueError(
            f"Expected {expected_feature_count} SHAP values, got shape {sv.shape}."
        )
    if not np.isfinite(base_value) or not np.all(np.isfinite(sv)):
        raise ValueError("SHAP output contains non-finite values (NaN or Infinity).")

    return sv, base_value


def create_tree_explainer(estimator: Any) -> Any:
    """Instantiate shap.TreeExplainer for the saved Random Forest estimator."""
    import shap

    # Verify binary positive class exists before constructing explainer
    resolve_positive_class_index(getattr(estimator, "classes_", None), positive_label=1)
    return shap.TreeExplainer(estimator)


def explain_transformed_sample(
    explainer: Any,
    transformed_row: np.ndarray,
    feature_names: list[str],
    estimator_classes: Any,
    expected_feature_count: int = 74,
) -> dict[str, Any]:
    """
    Compute positive-class (Revenue=True) SHAP contributions for one transformed row.
    """
    if transformed_row.shape != (1, expected_feature_count):
        raise ValueError(
            f"Expected transformed row shape (1, {expected_feature_count}), got {transformed_row.shape}."
        )
    if len(feature_names) != expected_feature_count:
        raise ValueError(
            f"Expected {expected_feature_count} feature names, got {len(feature_names)}."
        )

    pos_idx = resolve_positive_class_index(estimator_classes, positive_label=1)
    raw_sv = explainer.shap_values(transformed_row)
    raw_ev = explainer.expected_value

    sv, base_value = extract_positive_class_shap(
        raw_shap_values=raw_sv,
        raw_expected_value=raw_ev,
        expected_feature_count=expected_feature_count,
        positive_class_index=pos_idx,
    )

    contributions = [
        {"feature": name, "contribution": round(float(val), 6)}
        for name, val in zip(feature_names, sv)
    ]

    # Top 3 positive contributors (descending: largest positive push first)
    top_positive = sorted(
        (item for item in contributions if item["contribution"] > 0),
        key=lambda item: item["contribution"],
        reverse=True,
    )[:3]

    # Top 3 negative contributors (ascending: strongest negative push first)
    top_negative = sorted(
        (item for item in contributions if item["contribution"] < 0),
        key=lambda item: item["contribution"],
    )[:3]

    return {
        "positive_class": 1,
        "base_value": round(float(base_value), 6),
        "top_positive_contributions": top_positive,
        "top_negative_contributions": top_negative,
        "feature_contributions": contributions,
        "explanation_note": SHAP_DISCLAIMER,
    }
