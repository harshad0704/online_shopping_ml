"""
Tests for Milestone 2 — Phase 2 (SHAP Local Explainability).

Run all tests from project root:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import math
import unittest
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from api.config import get_settings
from api.explainability import extract_positive_class_shap
from api.main import create_app
from src.preprocessing import PROJECT_ROOT


def _purchase_payload(**overrides: object) -> dict[str, object]:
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


def _non_purchase_payload(**overrides: object) -> dict[str, object]:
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


class TestSHAPFormatExtraction(unittest.TestCase):
    def test_list_based_shap_output_selects_class_1(self) -> None:
        c0 = np.full((1, 74), -0.01)
        c1 = np.full((1, 74), 0.02)
        sv, ev = extract_positive_class_shap([c0, c1], np.array([0.4, 0.6]), expected_feature_count=74, positive_class_index=1)
        self.assertEqual(sv.shape, (74,))
        self.assertTrue(np.allclose(sv, 0.02))
        self.assertAlmostEqual(ev, 0.6)

    def test_3d_array_shap_output_selects_class_1(self) -> None:
        arr = np.zeros((1, 74, 2))
        arr[0, :, 0] = -0.05
        arr[0, :, 1] = 0.03
        sv, ev = extract_positive_class_shap(arr, np.array([0.3, 0.7]), expected_feature_count=74, positive_class_index=1)
        self.assertEqual(sv.shape, (74,))
        self.assertTrue(np.allclose(sv, 0.03))
        self.assertAlmostEqual(ev, 0.7)

    def test_2d_array_shap_output_single_output(self) -> None:
        arr = np.full((1, 74), 0.01)
        sv, ev = extract_positive_class_shap(arr, np.array([0.5]), expected_feature_count=74, positive_class_index=1)
        self.assertEqual(sv.shape, (74,))
        self.assertAlmostEqual(ev, 0.5)

    def test_rejects_wrong_feature_count_class_dim_and_non_finite(self) -> None:
        with self.assertRaises(ValueError):
            extract_positive_class_shap(np.zeros((1, 73, 2)), np.array([0.5, 0.5]), expected_feature_count=74)
        with self.assertRaises(ValueError):
            extract_positive_class_shap(np.zeros((1, 74, 3)), np.array([0.3, 0.3, 0.4]), expected_feature_count=74)
        bad = np.zeros((1, 74, 2))
        bad[0, 5, 1] = np.nan
        with self.assertRaises(ValueError):
            extract_positive_class_shap(bad, np.array([0.5, 0.5]), expected_feature_count=74)
        with self.assertRaises(ValueError):
            extract_positive_class_shap(np.zeros((1, 74, 2)), np.array([0.5, np.inf]), expected_feature_count=74)


class TestExplainEndpoint(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = create_app(get_settings())
        cls.client_ctx = TestClient(cls.app)
        cls.client = cls.client_ctx.__enter__()
        cls.meta = json.loads((PROJECT_ROOT / "models" / "feature_metadata.json").read_text(encoding="utf-8"))

    @classmethod
    def tearDownClass(cls) -> None:
        cls.client_ctx.__exit__(None, None, None)

    def _assert_valid_explanation(self, payload: dict[str, object], expected_revenue: bool) -> dict:
        pred_resp = self.client.post("/api/predict", json=payload)
        exp_resp = self.client.post("/api/explain", json=payload)
        self.assertEqual(pred_resp.status_code, 200)
        self.assertEqual(exp_resp.status_code, 200)

        pred = pred_resp.json()
        exp = exp_resp.json()

        # Exact consistency with /api/predict
        for field in [
            "predicted_revenue",
            "predicted_label",
            "predicted_class",
            "purchase_probability",
            "threshold",
            "model_name",
            "unseen_categorical_features",
            "missing_features_imputed",
        ]:
            self.assertEqual(exp[field], pred[field], f"Mismatch on {field}")

        self.assertEqual(exp["predicted_revenue"], expected_revenue)
        self.assertEqual(exp["positive_class"], 1)

        # Exactly 74 aligned, finite SHAP contributions
        contribs = exp["feature_contributions"]
        self.assertEqual(len(contribs), 74)
        self.assertEqual([c["feature"] for c in contribs], self.meta["transformed_feature_names"])
        self.assertTrue(math.isfinite(exp["base_value"]))
        self.assertTrue(all(math.isfinite(c["contribution"]) for c in contribs))

        # Additivity check proves class 1 probability explanation matches predicted purchase_probability
        reconstructed = exp["base_value"] + sum(c["contribution"] for c in contribs)
        self.assertAlmostEqual(reconstructed, exp["purchase_probability"], places=3)

        # Top 3 positive ordered descending & strictly positive
        top_pos = exp["top_positive_contributions"]
        self.assertLessEqual(len(top_pos), 3)
        pos_vals = [c["contribution"] for c in top_pos]
        self.assertTrue(all(v > 0 for v in pos_vals))
        self.assertEqual(pos_vals, sorted(pos_vals, reverse=True))

        # Top 3 negative ordered ascending (most negative first) & strictly negative
        top_neg = exp["top_negative_contributions"]
        self.assertLessEqual(len(top_neg), 3)
        neg_vals = [c["contribution"] for c in top_neg]
        self.assertTrue(all(v < 0 for v in neg_vals))
        self.assertEqual(neg_vals, sorted(neg_vals))

        # Causal disclaimer present
        note = exp["explanation_note"].lower()
        self.assertIn("model", note)
        self.assertIn("causal", note)

        return exp

    def test_explain_purchase_sample(self) -> None:
        exp = self._assert_valid_explanation(_purchase_payload(), expected_revenue=True)
        # PageValues should be a leading positive driver on the high-intent sample
        self.assertEqual(exp["top_positive_contributions"][0]["feature"], "PageValues")

    def test_explain_non_purchase_sample(self) -> None:
        exp = self._assert_valid_explanation(_non_purchase_payload(), expected_revenue=False)
        # Negative push should dominate for the bounce session
        self.assertTrue(len(exp["top_negative_contributions"]) > 0)

    def test_explain_validates_bad_input_with_422(self) -> None:
        resp = self.client.post("/api/explain", json=_purchase_payload(BounceRates=1.5))
        self.assertEqual(resp.status_code, 422)

    def test_predict_keeps_working_if_shap_unavailable(self) -> None:
        with patch("api.services.create_tree_explainer", side_effect=RuntimeError("SHAP init failed")):
            app = create_app(get_settings())
            with TestClient(app) as client:
                # /health still healthy (core prediction artifacts loaded)
                h = client.get("/health")
                self.assertEqual(h.status_code, 200)
                self.assertEqual(h.json()["status"], "healthy")

                # /api/predict still works normally
                p = client.post("/api/predict", json=_purchase_payload())
                self.assertEqual(p.status_code, 200)
                self.assertTrue(p.json()["predicted_revenue"])

                # /api/explain returns safe 503 without leaking internal paths or exception text
                e = client.post("/api/explain", json=_purchase_payload())
                self.assertEqual(e.status_code, 503)
                self.assertNotIn("online_purchase_ml_pro", e.text.lower())
                self.assertNotIn("SHAP init failed", e.text)


if __name__ == "__main__":
    unittest.main()
