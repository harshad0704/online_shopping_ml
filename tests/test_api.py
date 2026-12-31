"""
Comprehensive API tests for Milestone 2 — Phase 1 (FastAPI Backend Foundation).

Run from project root:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import joblib
from fastapi.testclient import TestClient

from api.config import APISettings, get_settings
from api.main import create_app
from src.preprocessing import (
    PROJECT_ROOT,
    RANDOM_STATE,
    TEST_SIZE,
    load_dataset,
    predict_single_session,
    split_dataset,
)


def _high_intent_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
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
    payload.update(overrides)
    return payload


def _bounce_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "Administrative": 0,
        "Administrative_Duration": 0.0,
        "Informational": 0,
        "Informational_Duration": 0.0,
        "ProductRelated": 1,
        "ProductRelated_Duration": 0.0,
        "BounceRates": 0.2,
        "ExitRates": 0.2,
        "PageValues": 0.0,
        "SpecialDay": 0.0,
        "Month": "Feb",
        "OperatingSystems": 1,
        "Browser": 1,
        "Region": 1,
        "TrafficType": 1,
        "VisitorType": "Returning_Visitor",
        "Weekend": False,
    }
    payload.update(overrides)
    return payload


class TestFastAPIBackend(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = create_app(get_settings())
        cls.client_ctx = TestClient(cls.app)
        cls.client = cls.client_ctx.__enter__()
        cls.pipeline = joblib.load(PROJECT_ROOT / "models" / "best_ml_pipeline.joblib")
        cls.metrics_disk = json.loads((PROJECT_ROOT / "outputs" / "metrics.json").read_text(encoding="utf-8"))

    @classmethod
    def tearDownClass(cls) -> None:
        cls.client_ctx.__exit__(None, None, None)

    def test_root_endpoint(self) -> None:
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn("endpoints", data)
        self.assertEqual(data["primary_model"], "Random Forest (SMOTE)")
        self.assertIn("predict", data["endpoints"])
        self.assertNotIn("D:\\", resp.text)

    def test_health_endpoint_healthy_and_no_paths_leaked(self) -> None:
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["status"], "healthy")
        self.assertTrue(data["artifacts_loaded"])
        self.assertTrue(data["metrics_loaded"])
        self.assertTrue(data["mlp_config_loaded"])
        self.assertEqual(data["primary_model"], "Random Forest (SMOTE)")
        self.assertEqual(data["threshold"], 0.5)
        self.assertEqual(data["transformed_feature_count"], 74)
        self.assertNotIn("online_purchase_ml_pro", resp.text.lower())

    def test_stats_endpoint(self) -> None:
        resp = self.client.get("/api/stats")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["dataset_info"]["raw_rows"], 12330)
        self.assertEqual(data["dataset_info"]["rows_after_deduplication"], 12205)
        self.assertEqual(data["class_distribution"], self.metrics_disk["class_distribution"])
        self.assertEqual(data["mlp_threshold_config"]["validation_selected_threshold"], 0.65)
        self.assertEqual(data["mlp_threshold_config"]["baseline_threshold"], 0.5)

    def test_metrics_endpoint_preserves_m1_metrics_and_separate_mlp_threshold(self) -> None:
        resp = self.client.get("/api/metrics")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(len(data["models"]), 8)
        self.assertEqual(data["models"], self.metrics_disk["models"])
        self.assertEqual(data["best_traditional_ml_model"]["name"], "Random Forest (SMOTE)")
        self.assertEqual(data["mlp_threshold_config"]["baseline_threshold"], 0.5)
        self.assertEqual(data["mlp_threshold_config"]["validation_selected_threshold"], 0.65)

    def test_predict_purchase_session(self) -> None:
        resp = self.client.post("/api/predict", json=_high_intent_payload())
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertTrue(data["predicted_revenue"])
        self.assertEqual(data["predicted_label"], "Revenue=True")
        self.assertEqual(data["predicted_class"], 1)
        self.assertTrue(0.0 <= data["purchase_probability"] <= 1.0)
        self.assertEqual(data["threshold"], 0.5)
        self.assertEqual(data["model_name"], "Random Forest (SMOTE)")
        self.assertEqual(data["unseen_categorical_features"], [])
        self.assertEqual(data["missing_features_imputed"], [])

    def test_predict_non_purchase_session(self) -> None:
        resp = self.client.post("/api/predict", json=_bounce_payload())
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertFalse(data["predicted_revenue"])
        self.assertEqual(data["predicted_label"], "Revenue=False")
        self.assertEqual(data["predicted_class"], 0)
        self.assertTrue(0.0 <= data["purchase_probability"] <= 1.0)
        self.assertEqual(data["threshold"], 0.5)

    def test_predict_matches_direct_m1_pipeline(self) -> None:
        raw_df = load_dataset()
        _, X_test, _, _, _ = split_dataset(
            raw_df, test_size=TEST_SIZE, random_state=RANDOM_STATE, drop_duplicates=True
        )
        # Check consistency across 10 real untouched test sessions
        for i in range(10):
            row_dict = X_test.iloc[i].to_dict()
            # Ensure native JSON types
            api_payload = {
                k: (int(v) if isinstance(v, (int,)) else v)
                for k, v in row_dict.items()
            }
            resp = self.client.post("/api/predict", json=api_payload)
            self.assertEqual(resp.status_code, 200, f"Row {i} failed: {resp.text}")
            api_res = resp.json()
            direct_res = predict_single_session(row_dict, self.pipeline, threshold=0.5)
            self.assertEqual(api_res["predicted_revenue"], direct_res["predicted_revenue"])
            self.assertEqual(api_res["predicted_class"], direct_res["predicted_class"])
            self.assertAlmostEqual(
                api_res["purchase_probability"],
                direct_res["purchase_probability"],
                places=4,
            )

    def test_unseen_categorical_values_handled_gracefully(self) -> None:
        payload = _high_intent_payload(TrafficType=99, Month="Apr", VisitorType="VIP")
        resp = self.client.post("/api/predict", json=payload)
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertTrue(0.0 <= data["purchase_probability"] <= 1.0)
        self.assertEqual(sorted(data["unseen_categorical_features"]), ["Month", "TrafficType", "VisitorType"])

    def test_explicit_null_values_imputed_consistently(self) -> None:
        payload = _high_intent_payload(PageValues=None, Month=None)
        resp = self.client.post("/api/predict", json=payload)
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(sorted(data["missing_features_imputed"]), ["Month", "PageValues"])
        self.assertTrue(0.0 <= data["purchase_probability"] <= 1.0)

    def test_weekend_numeric_and_bool_variants_match(self) -> None:
        base_prob = self.client.post("/api/predict", json=_high_intent_payload(Weekend=True)).json()["purchase_probability"]
        for variant in [1, 1.0, "true", "TRUE", "yes"]:
            resp = self.client.post("/api/predict", json=_high_intent_payload(Weekend=variant))
            self.assertEqual(resp.status_code, 200, f"Failed for Weekend={variant!r}")
            self.assertEqual(resp.json()["purchase_probability"], base_prob)

    def test_missing_required_feature_returns_422(self) -> None:
        payload = _high_intent_payload()
        del payload["PageValues"]
        resp = self.client.post("/api/predict", json=payload)
        self.assertEqual(resp.status_code, 422)

    def test_invalid_feature_values_return_422(self) -> None:
        invalid_cases = [
            {"Administrative": -1},
            {"Administrative": True},
            {"ProductRelated": 2.5},
            {"ProductRelated_Duration": -10.0},
            {"BounceRates": 1.2},
            {"ExitRates": -0.05},
            {"PageValues": -5.0},
            {"SpecialDay": 1.5},
            {"Month": "   "},
            {"VisitorType": ""},
            {"OperatingSystems": 0},
            {"Browser": -2},
            {"Region": 2.5},
            {"TrafficType": "abc"},
            {"TrafficType": True},
            {"Weekend": "maybe"},
            {"Weekend": 2},
            {"UnexpectedExtraField": 123},
        ]
        for bad_override in invalid_cases:
            payload = _high_intent_payload(**bad_override)
            resp = self.client.post("/api/predict", json=payload)
            self.assertEqual(
                resp.status_code,
                422,
                f"Expected 422 for {bad_override}, got {resp.status_code}: {resp.text}",
            )

    def test_cors_restricts_origins(self) -> None:
        allowed = self.client.get("/health", headers={"Origin": "http://localhost:5173"})
        self.assertEqual(allowed.headers.get("access-control-allow-origin"), "http://localhost:5173")

        disallowed = self.client.get("/health", headers={"Origin": "https://evil.example.com"})
        self.assertIsNone(disallowed.headers.get("access-control-allow-origin"))


class TestMissingArtifactsHandling(unittest.TestCase):
    def test_degraded_health_and_503_without_leaking_paths(self) -> None:
        missing_dir = Path(PROJECT_ROOT) / "nonexistent_artifacts_dir_for_test"
        bad_settings = APISettings(
            preprocessor_path=missing_dir / "pre.joblib",
            estimator_path=missing_dir / "est.joblib",
            feature_metadata_path=missing_dir / "meta.json",
            metrics_path=missing_dir / "metrics.json",
            mlp_config_path=missing_dir / "mlp.json",
        )
        app = create_app(bad_settings)
        with TestClient(app) as client:
            h = client.get("/health")
            self.assertEqual(h.status_code, 503)
            self.assertEqual(h.json()["status"], "degraded")
            self.assertFalse(h.json()["artifacts_loaded"])
            self.assertNotIn("nonexistent_artifacts_dir_for_test", h.text)

            p = client.post("/api/predict", json=_high_intent_payload())
            self.assertEqual(p.status_code, 503)
            self.assertNotIn("nonexistent_artifacts_dir_for_test", p.text)

            s = client.get("/api/stats")
            self.assertEqual(s.status_code, 503)

            m = client.get("/api/metrics")
            self.assertEqual(m.status_code, 503)


if __name__ == "__main__":
    unittest.main()
