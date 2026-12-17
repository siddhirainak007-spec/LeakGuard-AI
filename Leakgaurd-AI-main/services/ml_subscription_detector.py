"""
LeakGuard AI - Machine Learning Subscription Detector
Provides real-time subscription classification and confidence estimation
using the pre-trained Random Forest Classifier pipeline.

Handles:
- Missing model files gracefully (no Flask crashes)
- Edge cases in transactions (invalid dates, 0 amount, single transaction, NaN gaps)
- Probability / confidence estimation
"""

import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Base directory for resolving model files portably
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "subscription_rf.joblib"

FEATURE_NAMES = [
    "transaction_count",
    "avg_gap_days",
    "gap_std_days",
    "avg_amount",
    "amount_cv",
    "amount_trend_pct",
    "keyword_match"
]

SUBSCRIPTION_KEYWORDS = [
    "netflix", "spotify", "amazon prime", "prime", "google one",
    "apple music", "youtube premium", "microsoft", "office 365",
    "adobe", "dropbox", "icloud", "hotstar", "disney", "zee5",
    "sonyliv", "jio fiber", "airtel xstream", "canva", "notion",
    "chatgpt", "gemini", "claude", "github", "aws", "slack",
    "gym", "fitness", "hulu", "crunchyroll", "coursera", "patreon"
]

DATE_FORMATS = [
    "%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%m/%d/%Y",
    "%d %b %Y", "%d %B %Y", "%b %d %Y", "%B %d %Y",
    "%b %d, %Y", "%B %d, %Y", "%d %b, %Y", "%d %B, %Y"
]


def parse_transaction_date(date_val: Any) -> Optional[datetime]:
    """Safely converts string or datetime value into datetime object. Returns None on failure."""
    if isinstance(date_val, datetime):
        return date_val
    if not date_val:
        return None

    date_str = str(date_val).strip()
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(date_str, fmt)
        except ValueError:
            continue
    try:
        # Fallback to dateutil if available
        from dateutil.parser import parse as dateutil_parse
        return dateutil_parse(date_str)
    except Exception:
        return None


class MLSubscriptionDetector:
    """
    Singleton-style inference service for subscription detection using Random Forest.
    Loads model once into memory and provides thread-safe prediction.
    """

    _instance: Optional["MLSubscriptionDetector"] = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self, model_path: Optional[Path] = None):
        if self._initialized:
            return
        self.model_path = Path(model_path) if model_path else MODEL_PATH
        self.model = None
        self._load_model()
        self._initialized = True

    def _load_model(self) -> bool:
        """Loads the persisted joblib model pipeline."""
        if not self.model_path.exists():
            logger.warning("ML Model not found at %s. Graceful fallback active.", self.model_path)
            self.model = None
            return False

        try:
            self.model = joblib.load(self.model_path)
            logger.info("Successfully loaded ML model from %s", self.model_path)
            return True
        except Exception as e:
            logger.error("Failed to load ML model from %s: %s", self.model_path, str(e))
            self.model = None
            return False

    @property
    def is_available(self) -> bool:
        """Returns True if a valid ML model pipeline is loaded and ready."""
        if self.model is None:
            # Try reloading once in case it was generated after app startup
            self._load_model()
        return self.model is not None

    @staticmethod
    def extract_features(merchant_name: str, items: List[Dict[str, Any]]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Extracts the 7 standard features from a merchant's transaction records.

        items is expected to be a list of dicts with 'date' and 'amount'.
        Handles missing dates, zero amounts, single transactions, and variable intervals.
        """
        valid_items = []
        for it in items:
            d = parse_transaction_date(it.get("date"))
            if d is None:
                continue
            try:
                amt = abs(float(it.get("amount", 0.0)))
            except (ValueError, TypeError):
                amt = 0.0
            valid_items.append({"date": d, "amount": amt})

        # Sort chronologically
        valid_items.sort(key=lambda x: x["date"])
        n = len(valid_items)

        if n == 0:
            feat_dict = {
                "transaction_count": 0,
                "avg_gap_days": np.nan,
                "gap_std_days": np.nan,
                "avg_amount": 0.0,
                "amount_cv": 0.0,
                "amount_trend_pct": 0.0,
                "keyword_match": 0
            }
            return pd.DataFrame([feat_dict], columns=FEATURE_NAMES), feat_dict

        amounts = [x["amount"] for x in valid_items]
        avg_amt = float(np.mean(amounts))

        if n >= 2 and avg_amt > 0:
            amt_std = float(np.std(amounts, ddof=1))
            amt_cv = float(amt_std / avg_amt)
        else:
            amt_cv = 0.0

        if n >= 2 and amounts[0] > 0:
            amt_trend = float(((amounts[-1] - amounts[0]) / amounts[0]) * 100.0)
        else:
            amt_trend = 0.0

        dates = [x["date"] for x in valid_items]
        if n >= 2:
            gaps = [(dates[i] - dates[i - 1]).days for i in range(1, n)]
            avg_gap = float(np.mean(gaps))
            gap_std = float(np.std(gaps, ddof=1)) if len(gaps) >= 2 else 0.0
        else:
            avg_gap = np.nan
            gap_std = np.nan

        merchant_clean = str(merchant_name).lower().strip()
        kw_match = 1 if any(kw in merchant_clean for kw in SUBSCRIPTION_KEYWORDS) else 0

        feat_dict = {
            "transaction_count": n,
            "avg_gap_days": avg_gap,
            "gap_std_days": gap_std,
            "avg_amount": round(avg_amt, 2),
            "amount_cv": round(amt_cv, 4),
            "amount_trend_pct": round(amt_trend, 2),
            "keyword_match": kw_match
        }

        df_features = pd.DataFrame([feat_dict], columns=FEATURE_NAMES)
        return df_features, feat_dict

    def predict(self, merchant_name: str, items: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Predicts whether a merchant transaction history is a subscription.

        Returns structured dictionary:
        {
            "is_subscription": bool,
            "confidence": float,  # 0.0 to 100.0
            "algorithm": "Random Forest",
            "features": dict,
            "error": Optional[str]
        }
        """
        df_features, feat_dict = self.extract_features(merchant_name, items)

        if not self.is_available:
            return {
                "is_subscription": False,
                "confidence": 0.0,
                "algorithm": "Unavailable",
                "features": feat_dict,
                "error": "Model file not found"
            }

        try:
            prediction = self.model.predict(df_features)[0]
            probabilities = self.model.predict_proba(df_features)[0]

            is_sub = bool(prediction == 1)
            # Confidence is the probability of the predicted class
            prob_sub = float(probabilities[1]) if len(probabilities) > 1 else float(prediction)
            confidence = round((prob_sub if is_sub else (1.0 - prob_sub)) * 100.0, 1)

            return {
                "is_subscription": is_sub,
                "confidence": confidence,
                "algorithm": "Random Forest",
                "features": feat_dict,
                "error": None
            }
        except Exception as e:
            logger.exception("Prediction failed for merchant '%s': %s", merchant_name, str(e))
            return {
                "is_subscription": False,
                "confidence": 0.0,
                "algorithm": "Random Forest (Error)",
                "features": feat_dict,
                "error": str(e)
            }


# Module-level convenience functions
_default_detector: Optional[MLSubscriptionDetector] = None


def get_detector() -> MLSubscriptionDetector:
    global _default_detector
    if _default_detector is None:
        _default_detector = MLSubscriptionDetector()
    return _default_detector


def predict_subscription(merchant_name: str, items: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Convenience functional interface for subscription prediction."""
    return get_detector().predict(merchant_name, items)
