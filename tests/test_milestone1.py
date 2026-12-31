"""
Automated verification tests for Milestone 1 (ML Core).

Run from project root:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import os
import unittest
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import joblib
import numpy as np
import pandas as pd
from tensorflow import keras

from src.preprocessing import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    PROJECT_ROOT,
    RANDOM_STATE,
    TEST_SIZE,
    _normalize_bool_token,
    encode_target,
    load_dataset,
    predict_single_session,
    prepare_features,
    split_dataset,
)

MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"


def _sample_session(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "Administrative": 4,
        "Administrative_Duration": 120.0,
        "Informational": 1,
        "Informational_Duration": 35.0,
        "ProductRelated": 38,
        "ProductRelated_Duration": 1520.0,
        "BounceRates": 0.002,
        "ExitRates": 0.015,
        "PageValues": 42.5,
        "SpecialDay": 0.0,
        "Month": "Nov",
        "OperatingSystems": 2,
        "Browser": 2,
        "Region": 1,
        "TrafficType": 2,
        "VisitorType": "New_Visitor",
        "Weekend": False,
    }
    base.update(overrides)
    return base


class TestBooleanNormalization(unittest.TestCase):
    def test_python_and_numpy_booleans(self) -> None:
        self.assertEqual(_normalize_bool_token(True), "True")
        self.assertEqual(_normalize_bool_token(False), "False")
        self.assertEqual(_normalize_bool_token(np.bool_(True)), "True")
        self.assertEqual(_normalize_bool_token(np.bool_(False)), "False")

    def test_string_booleans(self) -> None:
        for val in ["True", "true", "TRUE", " True ", "yes", "1", "1.0"]:
            self.assertEqual(_normalize_bool_token(val), "True", f"Failed on {val!r}")
        for val in ["False", "false", "FALSE", " False ", "no", "0", "0.0"]:
            self.assertEqual(_normalize_bool_token(val), "False", f"Failed on {val!r}")

    def test_numeric_booleans(self) -> None:
        self.assertEqual(_normalize_bool_token(1), "True")
        self.assertEqual(_normalize_bool_token(0), "False")
        self.assertEqual(_normalize_bool_token(np.int64(1)), "True")
        self.assertEqual(_normalize_bool_token(np.int64(0)), "False")
        self.assertEqual(_normalize_bool_token(1.0), "True")
        self.assertEqual(_normalize_bool_token(0.0), "False")
        self.assertEqual(_normalize_bool_token(np.float64(1.0)), "True")
        self.assertEqual(_normalize_bool_token(np.float64(0.0)), "False")

    def test_missing_values_preserved_as_nan(self) -> None:
        self.assertTrue(pd.isna(_normalize_bool_token(None)))
        self.assertTrue(pd.isna(_normalize_bool_token(np.nan)))
        self.assertTrue(pd.isna(_normalize_bool_token(pd.NA)))

    def test_invalid_boolean_inputs_raise(self) -> None:
        for bad in ["maybe", "invalid", "", 2, -1, 0.5, 1.5, np.float64(2.0)]:
            with self.assertRaises(ValueError, msg=f"Did not raise for {bad!r}"):
                _normalize_bool_token(bad)

    def test_prepare_features_normalizes_weekend_float(self) -> None:
        df = pd.DataFrame([_sample_session(Weekend=1.0), _sample_session(Weekend=0.0)])
        prepared = prepare_features(df)
        self.assertEqual(prepared["Weekend"].tolist(), ["True", "False"])

    def test_encode_target_accepts_numeric_and_rejects_invalid(self) -> None:
        encoded = encode_target(pd.Series([0, 1, 0.0, 1.0, "TRUE", "false", True, False]))
        self.assertEqual(encoded.tolist(), [0, 1, 0, 1, 1, 0, 1, 0])
        with self.assertRaises(ValueError):
            encode_target(pd.Series([0, 1, 2]))


class TestLeakageAndSplit(unittest.TestCase):
    def test_deduplicated_stratified_split_has_zero_overlap(self) -> None:
        raw_df = load_dataset()
        self.assertEqual(raw_df.shape, (12330, 18))

        X_train, X_test, y_train, y_test, meta = split_dataset(
            raw_df,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            drop_duplicates=True,
        )
        self.assertEqual(meta["duplicate_rows_found"], 125)
        self.assertEqual(len(X_train) + len(X_test), 12205)

        # Stratified ratio preserved
        self.assertAlmostEqual(y_train.mean(), y_test.mean(), places=3)

        # Zero exact feature-vector overlap between train and test
        train_set = set(map(tuple, X_train.to_numpy()))
        test_set = set(map(tuple, X_test.to_numpy()))
        self.assertEqual(len(train_set & test_set), 0)

    def test_saved_pipeline_contains_no_resampler(self) -> None:
        pipe = joblib.load(MODELS_DIR / "best_ml_pipeline.joblib")
        step_names = [name for name, _ in pipe.steps]
        self.assertEqual(step_names, ["preprocessor", "classifier"])


class TestArtifactsAndConsistency(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.pipeline = joblib.load(MODELS_DIR / "best_ml_pipeline.joblib")
        cls.preprocessor = joblib.load(MODELS_DIR / "best_ml_preprocessor.joblib")
        cls.estimator = joblib.load(MODELS_DIR / "best_ml_estimator.joblib")
        cls.mlp_model = keras.models.load_model(MODELS_DIR / "mlp_model.keras")
        cls.mlp_pre = joblib.load(MODELS_DIR / "mlp_preprocessor.joblib")
        cls.meta = json.loads((MODELS_DIR / "feature_metadata.json").read_text(encoding="utf-8"))
        cls.mlp_cfg = json.loads((MODELS_DIR / "mlp_config.json").read_text(encoding="utf-8"))
        cls.metrics = json.loads((OUTPUTS_DIR / "metrics.json").read_text(encoding="utf-8"))

    def test_json_validity_and_required_keys(self) -> None:
        for key in [
            "dataset_info",
            "split_info",
            "class_distribution",
            "models",
            "best_traditional_ml_model",
            "best_overall_model",
        ]:
            self.assertIn(key, self.metrics)
        self.assertEqual(len(self.metrics["models"]), 8)

    def test_feature_name_alignment(self) -> None:
        pre_names = list(self.preprocessor.get_feature_names_out())
        mlp_names = list(self.mlp_pre.get_feature_names_out())
        self.assertEqual(len(pre_names), 74)
        self.assertEqual(pre_names, self.meta["transformed_feature_names"])
        self.assertEqual(mlp_names, self.mlp_cfg["transformed_feature_names"])
        self.assertEqual(pre_names, mlp_names)
        self.assertEqual(self.estimator.n_features_in_, 74)
        self.assertEqual(self.mlp_model.input_shape, (None, 74))

    def test_pipeline_vs_standalone_prediction_consistency(self) -> None:
        raw_df = load_dataset()
        _, X_test, _, _, _ = split_dataset(
            raw_df, test_size=TEST_SIZE, random_state=RANDOM_STATE, drop_duplicates=True
        )
        p_pipe = self.pipeline.predict_proba(X_test)
        p_split = self.estimator.predict_proba(self.preprocessor.transform(X_test))
        self.assertTrue(np.allclose(p_pipe, p_split, atol=1e-12))
        self.assertTrue(np.array_equal(p_pipe.argmax(axis=1), p_split.argmax(axis=1)))

    def test_unseen_category_and_missing_values_handled(self) -> None:
        unseen_session = _sample_session(TrafficType=99, OperatingSystems=2.0, Weekend=1.0)
        res_ml = predict_single_session(unseen_session, self.pipeline)
        res_mlp = predict_single_session(
            unseen_session, self.mlp_model, preprocessor=self.mlp_pre, is_keras=True
        )
        self.assertTrue(0.0 <= res_ml["purchase_probability"] <= 1.0)
        self.assertTrue(0.0 <= res_mlp["purchase_probability"] <= 1.0)

        nan_df = prepare_features(pd.DataFrame([{c: np.nan for c in ALL_FEATURES}]))
        transformed = self.preprocessor.transform(nan_df)
        self.assertEqual(transformed.shape, (1, 74))
        self.assertFalse(np.isnan(transformed).any())

    def test_weekend_float_matches_boolean_prediction(self) -> None:
        p_bool = predict_single_session(_sample_session(Weekend=True), self.pipeline)
        p_float = predict_single_session(_sample_session(Weekend=1.0), self.pipeline)
        p_int = predict_single_session(_sample_session(Weekend=1), self.pipeline)
        self.assertEqual(p_bool, p_float)
        self.assertEqual(p_bool, p_int)

    def test_notebooks_executed_without_errors(self) -> None:
        for nb_name in ["01_eda.ipynb", "02_model_analysis.ipynb"]:
            nb = json.loads((NOTEBOOKS_DIR / nb_name).read_text(encoding="utf-8"))
            code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
            for cell in code_cells:
                self.assertIsNotNone(cell.get("execution_count"), f"Unexecuted cell in {nb_name}")
                for out in cell.get("outputs", []):
                    self.assertNotEqual(out.get("output_type"), "error", f"Error output in {nb_name}")


if __name__ == "__main__":
    unittest.main()
