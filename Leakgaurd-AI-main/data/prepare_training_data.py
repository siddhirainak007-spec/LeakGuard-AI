"""
LeakGuard AI - Dataset Preparation Script
Generates a realistic, well-balanced dataset of recurring subscription
and non-subscription transaction patterns for training the Random Forest Classifier.

Dataset Columns:
- transaction_count : Number of transactions for the merchant
- avg_gap_days      : Mean number of days between consecutive transactions
- gap_std_days      : Standard deviation of gap days between transactions
- avg_amount        : Mean transaction amount
- amount_cv         : Coefficient of variation (std / mean) of transaction amounts
- amount_trend_pct  : Percent change in amount from initial to latest transaction
- keyword_match     : Binary flag (1 if merchant name matches known subscription keywords, 0 otherwise)
- label             : Binary target (1 = Subscription, 0 = Non-subscription)

DOCUMENTATION ON SYNTHETIC DATA:
Because real personal bank statements contain sensitive financial data that cannot
be committed into version control, this script generates representative transaction patterns
modeled directly after real-world banking consumer behavior:
  * Regular monthly/weekly/yearly recurring services (entertainment, cloud, SaaS, gym, utilities)
  * Non-recurring spending (groceries, food delivery, shopping, ad-hoc travel, irregular shopping)
  * Edge cases (price increases, single transactions, missing intervals, zero-variance charges)

The generated dataset is strictly partitioned and saved to data/subscription_training_data.csv.
"""

import random
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
import pandas as pd

# Seed for deterministic reproducibility
random.seed(42)
np.random.seed(42)

SUBSCRIPTION_KEYWORDS = [
    "netflix", "spotify", "amazon prime", "prime", "google one",
    "apple music", "youtube premium", "microsoft", "office 365",
    "adobe", "dropbox", "icloud", "hotstar", "disney", "zee5",
    "sonyliv", "jio fiber", "airtel xstream", "canva", "notion",
    "chatgpt", "gemini", "claude", "github", "aws", "slack",
    "gym", "fitness", "hulu", "crunchyroll", "coursera", "patreon"
]

# Common subscription merchant profiles (name, typical cadences, typical amount range, keyword_match)
SUBSCRIPTION_PROFILES = [
    # Entertainment / Streaming
    ("Netflix", "monthly", (199, 649), 1),
    ("Spotify Premium", "monthly", (119, 179), 1),
    ("Disney+ Hotstar", "yearly", (899, 1499), 1),
    ("Amazon Prime", "yearly", (1499, 1499), 1),
    ("YouTube Premium", "monthly", (129, 189), 1),
    ("Apple Music", "monthly", (99, 149), 1),
    ("SonyLIV", "yearly", (699, 999), 1),
    ("Zee5 Premium", "yearly", (599, 899), 1),
    ("Crunchyroll", "monthly", (79, 99), 1),
    ("Hulu", "monthly", (599, 999), 1),
    # Cloud & SaaS Productivity
    ("Google One 100GB", "monthly", (130, 210), 1),
    ("iCloud 50GB", "monthly", (75, 75), 1),
    ("Dropbox Plus", "monthly", (800, 1100), 1),
    ("Microsoft 365 Personal", "yearly", (4199, 4899), 1),
    ("Adobe Creative Cloud", "monthly", (1675, 4230), 1),
    ("Canva Pro", "monthly", (499, 499), 1),
    ("Notion Plus", "monthly", (800, 1000), 1),
    ("ChatGPT Plus", "monthly", (1650, 1999), 1),
    ("GitHub Copilot", "monthly", (830, 1000), 1),
    ("Slack Pro", "monthly", (650, 950), 1),
    ("Claude Pro", "monthly", (1650, 1999), 1),
    # Subscriptions WITHOUT matching keywords (crucial so ML learns cadence patterns, not just keywords!)
    ("Gold's Fitness Center", "monthly", (1800, 2500), 1),
    ("Iron Core Gym", "monthly", (1500, 2200), 1),
    ("Urban Yoga Studio", "monthly", (1200, 1800), 0),
    ("Apartment Rental Maintenance", "monthly", (3000, 4500), 0),
    ("Times Internet Newsletter", "monthly", (199, 299), 0),
    ("The Ken Daily", "yearly", (2499, 3499), 0),
    ("Substack Publication", "monthly", (400, 600), 0),
    ("Broadband Fiber 100Mbps", "monthly", (799, 999), 0),
    ("AquaWater RO Rental", "monthly", (399, 499), 0),
    ("Vidyut Power Grid Fixed Auto-debit", "monthly", (650, 900), 0),
    ("DigitalOcean Droplet Host", "monthly", (450, 1200), 0),
    ("Heroku Dyno Tier", "monthly", (550, 1500), 0),
    ("Namecheap Domain Renewal", "yearly", (850, 1400), 0),
    ("Nord Security Access", "yearly", (2999, 3999), 0),
    ("Weekly Meal Prep Box", "weekly", (750, 950), 0),
    ("CleanLaundry Weekly Service", "weekly", (350, 500), 0),
    ("Swimming Pool Club", "monthly", (1200, 2000), 0),
]

NON_SUBSCRIPTION_PROFILES = [
    # Food & Grocery Delivery (irregular frequency, irregular amounts)
    ("Swiggy", (150, 1200)),
    ("Zomato", (120, 1500)),
    ("Blinkit", (200, 2500)),
    ("Zepto Quick Commerce", (180, 1900)),
    ("Instamart", (250, 2200)),
    ("BigBasket", (600, 3500)),
    ("Starbucks Coffee", (250, 850)),
    ("Cafe Coffee Day", (180, 600)),
    ("McDonald's", (199, 750)),
    ("Dominos Pizza", (300, 1200)),
    ("Local Supermarket", (450, 4200)),
    ("Apollo Pharmacy", (80, 2100)),
    # E-commerce & Retail
    ("Amazon India Marketplace", (299, 15000)),
    ("Flipkart Internet", (450, 12000)),
    ("Myntra Fashion", (599, 6500)),
    ("Zara Retail Store", (1500, 8900)),
    ("H&M Clothing", (999, 5400)),
    ("Decathlon Sports", (399, 7800)),
    ("IKEA Home Furnishings", (800, 18500)),
    ("Croma Electronics", (1200, 35000)),
    ("Reliance Digital", (950, 28000)),
    # Travel & Commute (sporadic)
    ("Uber India", (80, 1400)),
    ("Ola Cabs", (95, 1100)),
    ("Rapido Bike Taxi", (40, 250)),
    ("IRCTC Train Ticket", (250, 3500)),
    ("MakeMyTrip Flight Booking", (3500, 18000)),
    ("Goibibo Hotel Stay", (1800, 8500)),
    ("Indian Oil Fuel Station", (500, 4500)),
    ("Bharat Petroleum Fuel", (400, 3800)),
    ("Shell Gas Station", (600, 4200)),
    ("Fastag Toll Payment", (40, 300)),
    # Peer-to-Peer & Ad-hoc Charges
    ("UPI Transfer to Rohit", (100, 5000)),
    ("UPI Transfer to Priya", (50, 3000)),
    ("Dr. Sharma Clinic Consultation", (500, 1500)),
    ("BookMyShow Cinema", (300, 1600)),
    ("Urban Company Salon Service", (499, 2500)),
    ("Car Wash Express", (300, 800)),
    ("Electricity Discretionary Bill", (800, 4500)),
    ("Mobile Ad-hoc Recharge", (199, 699)),
]


def extract_features(merchant_name, items):
    """
    Computes standard features from a merchant's transaction list.
    Handles single transactions, zero amounts, and irregular gaps gracefully.
    """
    n = len(items)
    if n == 0:
        return {
            "transaction_count": 0,
            "avg_gap_days": np.nan,
            "gap_std_days": np.nan,
            "avg_amount": 0.0,
            "amount_cv": 0.0,
            "amount_trend_pct": 0.0,
            "keyword_match": 0
        }

    amounts = [abs(float(x["amount"])) for x in items]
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

    dates = [x["date"] for x in items]
    if n >= 2:
        gaps = [(dates[i] - dates[i - 1]).days for i in range(1, n)]
        avg_gap = float(np.mean(gaps))
        gap_std = float(np.std(gaps, ddof=1)) if len(gaps) >= 2 else 0.0
    else:
        avg_gap = np.nan
        gap_std = np.nan

    merchant_lower = merchant_name.lower().strip()
    kw_match = 1 if any(kw in merchant_lower for kw in SUBSCRIPTION_KEYWORDS) else 0

    return {
        "transaction_count": n,
        "avg_gap_days": avg_gap,
        "gap_std_days": gap_std,
        "avg_amount": round(avg_amt, 2),
        "amount_cv": round(amt_cv, 4),
        "amount_trend_pct": round(amt_trend, 2),
        "keyword_match": kw_match
    }


def generate_subscription_sample():
    """Generates a realistic subscription history for one merchant."""
    merchant_tuple = random.choice(SUBSCRIPTION_PROFILES)
    name, cadence, amt_range, _ = merchant_tuple

    # Variation on merchant name representation
    name_variant = name if random.random() > 0.15 else f"{name} Digital"

    if cadence == "monthly":
        n_txns = random.randint(2, 18)
        base_gap = 30
        gap_jitter = random.choice([0, 1, 2])
        base_amt = round(random.uniform(amt_range[0], amt_range[1]), 2)
    elif cadence == "weekly":
        n_txns = random.randint(3, 20)
        base_gap = 7
        gap_jitter = random.choice([0, 1])
        base_amt = round(random.uniform(amt_range[0], amt_range[1]), 2)
    else:  # yearly
        n_txns = random.randint(2, 4)
        base_gap = 365
        gap_jitter = random.choice([0, 1, 3])
        base_amt = round(random.uniform(amt_range[0], amt_range[1]), 2)

    # Start date in the past
    current_date = datetime(2026, 1, 1) - timedelta(days=n_txns * base_gap)
    items = []

    # Decide if there is a realistic price hike in between
    has_price_hike = random.random() < 0.20
    hike_step = random.randint(1, max(1, n_txns - 1)) if has_price_hike else 999
    hike_factor = random.choice([1.10, 1.15, 1.20])

    for i in range(n_txns):
        amt = base_amt if i < hike_step else round(base_amt * hike_factor, 2)
        # Small random noise in gap days (+/- jitter)
        actual_gap = max(1, base_gap + random.randint(-gap_jitter, gap_jitter))
        current_date += timedelta(days=actual_gap)
        items.append({"date": current_date, "amount": amt})

    feats = extract_features(name_variant, items)
    feats["merchant_name"] = name_variant
    feats["label"] = 1
    return feats


def generate_non_subscription_sample():
    """Generates a realistic non-subscription history (discretionary, one-off, or irregular)."""
    name, amt_range = random.choice(NON_SUBSCRIPTION_PROFILES)
    name_variant = name if random.random() > 0.2 else f"{name} Store"

    # Category of non-sub:
    # A: One-off transaction (count = 1)
    # B: Multiple ad-hoc transactions with highly variable gaps and amounts
    # C: Multiple transactions with close gaps (e.g. Swiggy ordered 3 times in one week)
    sample_type = random.choice(["single", "ad_hoc_irregular", "bursty"])

    if sample_type == "single":
        items = [{"date": datetime(2026, 2, random.randint(1, 28)), "amount": round(random.uniform(amt_range[0], amt_range[1]), 2)}]
    elif sample_type == "ad_hoc_irregular":
        n_txns = random.randint(2, 12)
        items = []
        cur = datetime(2025, 6, 1)
        for _ in range(n_txns):
            # Highly variable gaps: anywhere from 2 to 65 days
            cur += timedelta(days=random.randint(2, 65))
            amt = round(random.uniform(amt_range[0], amt_range[1]), 2)
            items.append({"date": cur, "amount": amt})
    else:  # bursty
        n_txns = random.randint(3, 8)
        items = []
        cur = datetime(2025, 10, 1)
        for _ in range(n_txns):
            # Bursty gaps: 1 to 4 days
            cur += timedelta(days=random.randint(1, 5))
            amt = round(random.uniform(amt_range[0], amt_range[1]), 2)
            items.append({"date": cur, "amount": amt})

    feats = extract_features(name_variant, items)
    feats["merchant_name"] = name_variant
    feats["label"] = 0
    return feats


def create_dataset(n_samples=1200):
    """Generates balanced training data and saves to disk."""
    records = []
    n_per_class = n_samples // 2

    for _ in range(n_per_class):
        records.append(generate_subscription_sample())

    for _ in range(n_per_class):
        records.append(generate_non_subscription_sample())

    random.shuffle(records)
    df = pd.DataFrame(records)

    target_dir = Path(__file__).resolve().parent
    target_dir.mkdir(parents=True, exist_ok=True)
    out_csv = target_dir / "subscription_training_data.csv"

    # Save complete dataset with merchant_name for traceability
    df.to_csv(out_csv, index=False)
    print(f"Created training dataset with {len(df)} samples ({df['label'].value_counts().to_dict()}) at: {out_csv}")
    return out_csv


if __name__ == "__main__":
    create_dataset()
