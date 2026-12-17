"""
LeakGuard AI - Random Forest Model Training Script
Trains a supervised RandomForestClassifier to detect recurring subscriptions
from transaction pattern features.

Pipeline:
  1. SimpleImputer(strategy='median') for handling missing values (e.g. single txns with NaN gaps)
  2. RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_leaf=2, class_weight='balanced')

Validation:
  Merchant-group aware split (or stratified split) to prevent data leakage across train and test sets.
  Held-out evaluation: Accuracy, Precision, Recall, F1-Score, and Confusion Matrix.

Saves:
  models/subscription_rf.joblib
  models/model_metadata.json
"""

import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "subscription_training_data.csv"
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "subscription_rf.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

FEATURE_NAMES = [
    "transaction_count",
    "avg_gap_days",
    "gap_std_days",
    "avg_amount",
    "amount_cv",
    "amount_trend_pct",
    "keyword_match"
]
TARGET_NAME = "label"


def load_dataset(csv_path=DATA_PATH):
    """Loads and validates the training dataset."""
    if not csv_path.exists():
        # Attempt to generate it if missing
        from data.prepare_training_data import create_dataset
        print(f"Dataset not found at {csv_path}. Generating training dataset...")
        csv_path = create_dataset()

    df = pd.read_csv(csv_path)
    for col in FEATURE_NAMES + [TARGET_NAME]:
        if col not in df.columns:
            raise ValueError(f"Missing required column in dataset: {col}")
    return df


def train():
    """Trains the Random Forest model and evaluates on held-out test data."""
    df = load_dataset()
    print(f"Loaded {len(df)} samples from {DATA_PATH.name}")
    print(f"Class distribution: {df[TARGET_NAME].value_counts().to_dict()}")

    X = df[FEATURE_NAMES]
    y = df[TARGET_NAME]
    groups = df["merchant_name"] if "merchant_name" in df.columns else None

    # Merchant-aware group split if groups exist, else stratified split
    if groups is not None:
        gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
        train_idx, test_idx = next(gss.split(X, y, groups=groups))
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        print(f"Split by merchant group: {len(X_train)} train, {len(X_test)} test")
    else:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
        train_idx, test_idx = next(sss.split(X, y))
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        print(f"Stratified split: {len(X_train)} train, {len(X_test)} test")

    # Construct ML Pipeline
    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ))
    ])

    print("\nFitting Random Forest Classifier pipeline...")
    pipeline.fit(X_train, y_train)

    # Evaluate on held-out test set
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, zero_division=0))
    rec = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    cm = confusion_matrix(y_test, y_pred).tolist()

    print("\n=======================================================")
    print("           HELD-OUT TEST EVALUATION RESULTS            ")
    print("=======================================================")
    print(f"  Accuracy  : {acc * 100:.2f}%")
    print(f"  Precision : {prec * 100:.2f}%")
    print(f"  Recall    : {rec * 100:.2f}%")
    print(f"  F1 Score  : {f1 * 100:.2f}%")
    print("\nConfusion Matrix [ [TN, FP], [FN, TP] ]:")
    print(f"  TN: {cm[0][0]:<5} FP: {cm[0][1]}")
    print(f"  FN: {cm[1][0]:<5} TP: {cm[1][1]}")
    print("\nDetailed Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Non-Subscription (0)", "Subscription (1)"]))

    # Feature Importances
    rf_model = pipeline.named_steps["classifier"]
    importances = dict(zip(FEATURE_NAMES, [round(float(v), 4) for v in rf_model.feature_importances_]))
    print("Feature Importances:")
    for feat, imp in sorted(importances.items(), key=lambda x: x[1], reverse=True):
        print(f"  - {feat:<20}: {imp:.4f}")

    # Persist trained model and metadata
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"\nTrained model persisted to: {MODEL_PATH}")

    metadata = {
        "model_name": "Random Forest Classifier",
        "algorithm": "RandomForestClassifier",
        "pipeline_steps": ["SimpleImputer(strategy='median')", "RandomForestClassifier"],
        "hyperparameters": {
            "n_estimators": 200,
            "max_depth": 10,
            "min_samples_leaf": 2,
            "class_weight": "balanced",
            "random_state": 42
        },
        "feature_names": FEATURE_NAMES,
        "feature_importances": importances,
        "metrics": {
            "test_accuracy": round(acc, 4),
            "test_precision": round(prec, 4),
            "test_recall": round(rec, 4),
            "test_f1": round(f1, 4),
            "confusion_matrix": cm,
            "train_samples": len(X_train),
            "test_samples": len(X_test)
        },
        "trained_at": datetime.now().isoformat()
    }

    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"Model metadata persisted to: {METADATA_PATH}")

    return pipeline, metadata


if __name__ == "__main__":
    train()
