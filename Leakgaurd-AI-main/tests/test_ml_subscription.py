"""
LeakGuard AI - Automated Test Suite for ML Subscription Detection
Tests:
  1. Feature extraction accuracy & robustness
  2. Edge cases (NaN gaps, single transactions, invalid dates, zero amounts)
  3. Model loading & pipeline inference
  4. Positive classification (recurring subscriptions)
  5. Negative classification (discretionary / irregular non-subscriptions)
  6. Subscriptions without keywords (pattern-based learning)
  7. Graceful fallback when model is unavailable
  8. Flask API endpoints (/api/detect, /api/subscriptions)
  9. End-to-end statement parsing & dashboard integration
"""

import math
import os
import unittest
from datetime import datetime
from pathlib import Path

# Setup project path for testing
PROJECT_ROOT = Path(__file__).resolve().parent.parent
import sys
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from services.ml_subscription_detector import (
    MLSubscriptionDetector,
    parse_transaction_date,
    predict_subscription
)
from services.recurring_detector import (
    detect_recurring,
    detect_frequency,
    average_gap,
    parse_date
)
from services.parser import StatementParser
from app import app


class TestFeatureEngineering(unittest.TestCase):
    """Tests feature extraction for consistency, types, and edge cases."""

    def setUp(self):
        self.detector = MLSubscriptionDetector()

    def test_regular_monthly_features(self):
        items = [
            {"date": "2026-01-01", "amount": 649.0},
            {"date": "2026-02-01", "amount": 649.0},
            {"date": "2026-03-01", "amount": 649.0},
        ]
        df_feats, feat_dict = self.detector.extract_features("Netflix Standard", items)
        self.assertEqual(feat_dict["transaction_count"], 3)
        self.assertAlmostEqual(feat_dict["avg_gap_days"], 29.5, delta=2.0)
        self.assertAlmostEqual(feat_dict["gap_std_days"], 2.12, delta=1.5)
        self.assertEqual(feat_dict["avg_amount"], 649.0)
        self.assertEqual(feat_dict["amount_cv"], 0.0)
        self.assertEqual(feat_dict["amount_trend_pct"], 0.0)
        self.assertEqual(feat_dict["keyword_match"], 1)

    def test_single_transaction_insufficient_history(self):
        items = [{"date": "2026-01-15", "amount": 2500.0}]
        df_feats, feat_dict = self.detector.extract_features("OneOff Retail", items)
        self.assertEqual(feat_dict["transaction_count"], 1)
        self.assertTrue(math.isnan(feat_dict["avg_gap_days"]))
        self.assertTrue(math.isnan(feat_dict["gap_std_days"]))
        self.assertEqual(feat_dict["avg_amount"], 2500.0)
        self.assertEqual(feat_dict["amount_cv"], 0.0)

    def test_invalid_dates_and_zero_amounts_handled(self):
        items = [
            {"date": "not-a-date", "amount": 100},
            {"date": None, "amount": "invalid"},
            {"date": "2026-01-01", "amount": 0},
            {"date": "2026-02-01", "amount": 0},
        ]
        df_feats, feat_dict = self.detector.extract_features("Zero Test", items)
        self.assertEqual(feat_dict["transaction_count"], 2)
        self.assertEqual(feat_dict["avg_amount"], 0.0)
        self.assertEqual(feat_dict["amount_cv"], 0.0)

    def test_date_parser_formats(self):
        self.assertIsInstance(parse_transaction_date("2026-05-15"), datetime)
        self.assertIsInstance(parse_transaction_date("15-05-2026"), datetime)
        self.assertIsInstance(parse_transaction_date("15/05/2026"), datetime)
        self.assertIsNone(parse_transaction_date("invalid_date_xyz"))


class TestModelPrediction(unittest.TestCase):
    """Tests model prediction inference and confidence output."""

    def setUp(self):
        self.detector = MLSubscriptionDetector()

    def test_model_is_available(self):
        self.assertTrue(self.detector.is_available, "Trained model pipeline must be available.")

    def test_subscription_classification(self):
        items = [
            {"date": "2026-01-05", "amount": 119.0},
            {"date": "2026-02-05", "amount": 119.0},
            {"date": "2026-03-05", "amount": 119.0},
        ]
        result = self.detector.predict("Spotify Music", items)
        self.assertTrue(result["is_subscription"])
        self.assertGreater(result["confidence"], 70.0)
        self.assertEqual(result["algorithm"], "Random Forest")

    def test_non_subscription_classification(self):
        items = [
            {"date": "2026-01-02", "amount": 150.0},
            {"date": "2026-01-05", "amount": 780.0},
            {"date": "2026-01-28", "amount": 320.0},
        ]
        result = self.detector.predict("Swiggy Delivery", items)
        self.assertFalse(result["is_subscription"])
        self.assertGreater(result["confidence"], 70.0)
        self.assertEqual(result["algorithm"], "Random Forest")

    def test_pattern_detection_without_keywords(self):
        # A gym or service with NO keyword match but strict monthly periodicity
        items = [
            {"date": "2026-01-10", "amount": 1500.0},
            {"date": "2026-02-10", "amount": 1500.0},
            {"date": "2026-03-10", "amount": 1500.0},
            {"date": "2026-04-10", "amount": 1500.0},
        ]
        result = self.detector.predict("Urban Yoga Studio Pass", items)
        self.assertTrue(result["is_subscription"])
        self.assertGreater(result["confidence"], 70.0)


class TestFallbackAndWorkflow(unittest.TestCase):
    """Tests integration into recurring_detector and fallback behavior."""

    def test_detect_recurring_with_ml(self):
        txs = [
            {"date": "2026-01-01", "merchant": "Netflix", "amount": 649},
            {"date": "2026-02-01", "merchant": "Netflix", "amount": 649},
            {"date": "2026-01-15", "merchant": "Uber India", "amount": 250},
            {"date": "2026-01-18", "merchant": "Uber India", "amount": 90},
        ]
        subs, summary = detect_recurring(txs)
        self.assertEqual(len(subs), 1)
        self.assertEqual(subs[0]["merchant"], "Netflix")
        self.assertEqual(subs[0]["ml_algorithm"], "Random Forest")
        self.assertTrue(subs[0]["is_subscription"])
        self.assertGreater(subs[0]["ml_confidence"], 80.0)
        self.assertEqual(summary["total_subscriptions"], 1)

    def test_fallback_when_model_unloaded(self):
        from services import recurring_detector
        original_get_detector = recurring_detector.get_detector
        try:
            # Force detector unavailable
            recurring_detector.get_detector = lambda: None
            txs = [
                {"date": "2026-01-05", "merchant": "Spotify", "amount": 119},
                {"date": "2026-02-05", "merchant": "Spotify", "amount": 119},
            ]
            subs, summary = recurring_detector.detect_recurring(txs)
            self.assertEqual(len(subs), 1)
            self.assertEqual(subs[0]["ml_algorithm"], "Rule-based Fallback")
            self.assertEqual(subs[0]["ml_confidence"], 80.0)
        finally:
            recurring_detector.get_detector = original_get_detector


class TestFlaskAPIAndUpload(unittest.TestCase):
    """Tests Flask application routes and API endpoints."""

    def setUp(self):
        app.config["TESTING"] = True
        self.client = app.test_client()

    def test_home_page_loads(self):
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)

    def test_api_detect_endpoint(self):
        payload = {
            "transactions": [
                {"date": "2026-01-01", "merchant": "Netflix", "amount": 649},
                {"date": "2026-02-01", "merchant": "Netflix", "amount": 649},
                {"date": "2026-01-03", "merchant": "Zomato", "amount": 420},
            ]
        }
        resp = self.client.post("/api/detect", json=payload)
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["status"], "success")
        self.assertEqual(len(data["subscriptions"]), 1)
        sub = data["subscriptions"][0]
        self.assertEqual(sub["merchant"], "Netflix")
        self.assertEqual(sub["ml_algorithm"], "Random Forest")
        self.assertIn("ml_confidence", sub)

    def test_api_subscriptions_empty_session(self):
        resp = self.client.get("/api/subscriptions")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["total_subscriptions"], 0)

    def test_sample_statement_parsing_and_detection(self):
        sample_csv = PROJECT_ROOT / "data" / "sample_statement.csv"
        self.assertTrue(sample_csv.exists(), "Sample statement CSV should exist")

        parser = StatementParser()
        txs = parser.parse(sample_csv)
        self.assertGreater(len(txs), 10)

        subs, summary = detect_recurring(txs)
        self.assertGreater(len(subs), 2)
        merchant_names = [s["merchant"] for s in subs]
        self.assertIn("Netflix Entertainment", merchant_names)
        self.assertIn("Spotify Premium", merchant_names)
        # Verify non-subscriptions are excluded
        self.assertNotIn("Swiggy Food Delivery", merchant_names)
        self.assertNotIn("Uber India Rides", merchant_names)

    def test_upload_and_dashboard_workflow(self):
        sample_csv = PROJECT_ROOT / "data" / "sample_statement.csv"
        with open(sample_csv, "rb") as f:
            resp = self.client.post(
                "/add-data-source",
                data={"statement": (f, "sample_statement.csv")},
                content_type="multipart/form-data",
                follow_redirects=True
            )
        self.assertEqual(resp.status_code, 200)
        page_html = resp.get_data(as_text=True)
        # Dashboard displays detected subscriptions and ML tag
        self.assertIn("Netflix Entertainment", page_html)
        self.assertIn("Random Forest", page_html)

        # Check subscriptions page
        sub_resp = self.client.get("/subscriptions")
        self.assertEqual(sub_resp.status_code, 200)
        sub_html = sub_resp.get_data(as_text=True)
        self.assertIn("Random Forest", sub_html)
        self.assertIn("Netflix Entertainment", sub_html)


if __name__ == "__main__":
    unittest.main()
