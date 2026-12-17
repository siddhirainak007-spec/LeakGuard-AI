"""
LeakGuard AI - Recurring Detector Service
Upgraded with genuine Machine Learning (Random Forest Classifier) as the primary
subscription classifier, while preserving complete backward compatibility and
a resilient rule-based fallback when the ML model is unavailable.
"""

from collections import defaultdict
from datetime import datetime
import logging
from statistics import mean
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Import ML detector (safe import with fallback)
try:
    from services.ml_subscription_detector import get_detector
except ImportError:
    try:
        from ml_subscription_detector import get_detector
    except ImportError:
        get_detector = None


DATE_FORMATS = [
    "%Y-%m-%d",
    "%d-%m-%Y",
    "%d/%m/%Y",
    "%m/%d/%Y",
    "%d %b %Y",
    "%d %B %Y",
    "%b %d %Y",
    "%B %d %Y",
    "%b %d, %Y",
    "%B %d, %Y",
    "%d %b, %Y",
    "%d %B, %Y",
]

SUBSCRIPTION_KEYWORDS = [
    "netflix",
    "spotify",
    "amazon prime",
    "prime",
    "google one",
    "apple music",
    "youtube premium",
    "microsoft",
    "office 365",
    "adobe",
    "dropbox",
    "icloud",
    "hotstar",
    "disney",
    "zee5",
    "sonyliv",
    "jio fiber",
    "airtel xstream",
    "canva",
    "notion",
    "chatgpt",
    "gemini",
    "claude",
    "github",
    "aws",
    "slack",
    "gym",
    "fitness",
    "coursera"
]


def parse_date(date_string):
    """
    Convert date string or datetime into datetime object.
    """
    if isinstance(date_string, datetime):
        return date_string

    if not date_string:
        raise ValueError("Empty date string")

    date_str = str(date_string).strip()
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(date_str, fmt)
        except ValueError:
            continue

    try:
        from dateutil.parser import parse as dateutil_parse
        return dateutil_parse(date_str)
    except Exception:
        pass

    raise ValueError(f"Unsupported date format: {date_string}")


def average_gap(dates):
    """
    Average number of days between transactions.
    """
    if len(dates) < 2:
        return None

    gaps = []
    for i in range(1, len(dates)):
        gaps.append((dates[i] - dates[i - 1]).days)

    return mean(gaps) if gaps else None


def detect_frequency(avg_days):
    """
    Detect billing frequency.
    """
    if avg_days is None:
        return None

    if 24 <= avg_days <= 36:
        return "Monthly"

    if 5 <= avg_days <= 9:
        return "Weekly"

    if 340 <= avg_days <= 380:
        return "Yearly"

    return None


def resolve_frequency_for_subscription(avg_days: Optional[float]) -> str:
    """
    Resolves the billing frequency for a classified subscription,
    defaulting gracefully when the interval does not strictly match standard buckets.
    """
    freq = detect_frequency(avg_days)
    if freq:
        return freq

    if avg_days is None:
        return "Monthly"

    if avg_days < 14:
        return "Weekly"
    elif avg_days < 180:
        return "Monthly"
    else:
        return "Yearly"


def detect_recurring(transactions: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Detect recurring subscriptions using the trained Machine Learning
    Random Forest Classifier as primary detector, with rule-based fallback.

    Input:
    [
        {
            "date": "2026-01-05",
            "merchant": "Netflix",
            "amount": 649
        }
    ]

    Returns:
    subscriptions (List[Dict]),
    summary (Dict)
    """
    merchant_groups = defaultdict(list)

    for tx in transactions:
        merchant_raw = tx.get("merchant", "")
        if not merchant_raw:
            continue
        merchant = str(merchant_raw).strip().title()

        try:
            parsed_d = parse_date(tx["date"])
            amt = abs(float(tx["amount"]))
            merchant_groups[merchant].append({
                "date": parsed_d,
                "amount": amt
            })
        except Exception as e:
            logger.debug("Skipping transaction due to parse error: %s (%s)", tx, str(e))
            continue

    subscriptions = []
    total_monthly_cost = 0.0
    total_yearly_cost = 0.0

    detector = None
    if get_detector is not None:
        try:
            det = get_detector()
            if det and det.is_available:
                detector = det
        except Exception as e:
            logger.warning("Could not initialize ML detector: %s. Using fallback.", str(e))

    for merchant, items in merchant_groups.items():
        if len(items) == 0:
            continue

        items.sort(key=lambda x: x["date"])
        dates = [x["date"] for x in items]
        amounts = [x["amount"] for x in items]
        avg_days = average_gap(dates)

        # ------------------------------------------------------------------
        # Primary: Machine Learning Classification (Random Forest)
        # ------------------------------------------------------------------
        if detector is not None:
            ml_result = detector.predict(merchant, items)
            is_subscription = ml_result.get("is_subscription", False)
            confidence = ml_result.get("confidence", 0.0)
            algorithm = ml_result.get("algorithm", "Random Forest")

            # Must have at least 2 transactions for recurring periodicity
            if len(items) < 2 and is_subscription:
                is_subscription = False

            if not is_subscription:
                continue

            frequency = resolve_frequency_for_subscription(avg_days)

        # ------------------------------------------------------------------
        # Fallback: Rule-based Pattern Detection
        # ------------------------------------------------------------------
        else:
            merchant_lower = merchant.lower()
            keyword_match = any(keyword in merchant_lower for keyword in SUBSCRIPTION_KEYWORDS)

            if not keyword_match or len(items) < 2:
                continue

            frequency = detect_frequency(avg_days)
            if frequency is None:
                continue

            is_subscription = True
            confidence = 80.0
            algorithm = "Rule-based Fallback"

        # ------------------------------------------------------------------
        # Subscription Attributes Calculation
        # ------------------------------------------------------------------
        current_price = amounts[-1]
        previous_price = amounts[-2] if len(amounts) >= 2 else amounts[-1]
        increase = current_price - previous_price
        price_changed = increase > 0
        change_percent = (
            round((increase / previous_price) * 100, 2)
            if previous_price > 0 else 0
        )

        # Unused subscription detection
        today = datetime.today()
        last_payment_date = dates[-1]
        days_since_last_payment = (today - last_payment_date).days

        if frequency == "Monthly":
            unused = days_since_last_payment > 60
            unused_months = max(0, round(days_since_last_payment / 30))
        elif frequency == "Weekly":
            unused = days_since_last_payment > 21
            unused_months = max(0, round(days_since_last_payment / 30))
        elif frequency == "Yearly":
            unused = days_since_last_payment > 400
            unused_months = max(0, round(days_since_last_payment / 30))
        else:
            unused = False
            unused_months = 0

        status = "Unused" if unused else "Active"

        subscription = {
            "merchant": merchant,
            "frequency": frequency,
            "amount": current_price,
            "previous_amount": previous_price,
            "change_percent": change_percent,
            "first_payment": dates[0].strftime("%Y-%m-%d"),
            "last_payment": dates[-1].strftime("%Y-%m-%d"),
            "payments": len(items),
            "price_changed": price_changed,
            "price_increase": round(increase, 2) if increase > 0 else 0,
            "unused": unused,
            "unused_months": unused_months,
            "status": status,
            # Machine Learning attributes
            "is_subscription": True,
            "confidence": confidence,
            "ml_confidence": confidence,
            "algorithm": algorithm,
            "ml_algorithm": algorithm,
        }

        subscriptions.append(subscription)

        if frequency == "Monthly":
            total_monthly_cost += current_price
            total_yearly_cost += current_price * 12
        elif frequency == "Yearly":
            total_yearly_cost += current_price
        elif frequency == "Weekly":
            total_monthly_cost += current_price * 4
            total_yearly_cost += current_price * 52

    summary = {
        "total_subscriptions": len(subscriptions),
        "monthly_cost": round(total_monthly_cost, 2),
        "yearly_cost": round(total_yearly_cost, 2),
    }

    return subscriptions, summary
