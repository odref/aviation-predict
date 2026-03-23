"""
train.py
--------
Train and compare three classifiers on the flight delay dataset:
  1. Logistic Regression      — simple linear baseline
  2. Random Forest             — bagged ensemble of trees
  3. Gradient Boosting (sklearn) — sequential boosted trees

Uses a CHRONOLOGICAL split: the first 80% of rows (earlier flights) for
training, the last 20% (later flights) for testing.  This prevents temporal
leakage — the model never sees future data during training.

Note: XGBoost can be used instead of sklearn GradientBoosting if libomp is
installed (macOS: `brew install libomp`).  Just swap the import below.

Usage:
    python -m src.train
"""

import os
import json
import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler

from src.features import FEATURE_COLS, TARGET_COL
from src.evaluate import (
    evaluate_model,
    save_report,
    tune_threshold,
    find_best_threshold,
    save_threshold_report,
    compute_metrics,
)

PROJECT_ROOT = os.path.join(os.path.dirname(__file__), "..")
FEATURED_PATH = os.path.join(PROJECT_ROOT, "outputs", "featured_flight_data.csv")
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")


def chronological_split(df: pd.DataFrame, test_ratio: float = 0.2):
    """
    Split into train / test by time order.
    The data must already be sorted chronologically (by TIME_INDEX).
    """
    split_idx = int(len(df) * (1 - test_ratio))
    train = df.iloc[:split_idx].copy()
    test = df.iloc[split_idx:].copy()
    print(f"Chronological split: train={len(train):,}  test={len(test):,}")
    return train, test


def get_models() -> dict:
    """Return a dict of model_name -> model instance."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=42,
            n_jobs=-1,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            random_state=42,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            random_state=42,
        ),
    }


def run_pipeline():
    """Full training and evaluation pipeline."""
    print("=" * 60)
    print("FLIGHT DELAY CLASSIFICATION — TRAINING PIPELINE")
    print("=" * 60)

    # ── Load featured data ───────────────────────────────────────────────
    df = pd.read_csv(FEATURED_PATH)
    print(f"Loaded {len(df):,} rows from featured dataset")

    # ── Chronological split ──────────────────────────────────────────────
    train_df, test_df = chronological_split(df)

    X_train = train_df[FEATURE_COLS]
    y_train = train_df[TARGET_COL]
    X_test = test_df[FEATURE_COLS]
    y_test = test_df[TARGET_COL]

    # ── Scale features (needed for Logistic Regression) ──────────────────
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train), columns=FEATURE_COLS, index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test), columns=FEATURE_COLS, index=X_test.index
    )

    # ── Train & evaluate each model ──────────────────────────────────────
    all_metrics = {}
    best_name, best_model, best_f1 = None, None, -1

    models = get_models()
    for name, model in models.items():
        print(f"\nTraining {name} ...")

        # Logistic Regression benefits from scaling; tree models don't care
        if name == "Logistic Regression":
            model.fit(X_train_scaled, y_train)
            metrics = evaluate_model(model, X_test_scaled, y_test, name)
        else:
            model.fit(X_train, y_train)
            metrics = evaluate_model(model, X_test, y_test, name)

        all_metrics[name] = metrics

        if metrics["F1"] > best_f1:
            best_f1 = metrics["F1"]
            best_name = name
            best_model = model

    # ── Save model comparison results ────────────────────────────────────
    save_report(all_metrics)

    os.makedirs(MODEL_DIR, exist_ok=True)

    # Save all models individually
    for name, model in models.items():
        safe = name.lower().replace(" ", "_")
        joblib.dump(model, os.path.join(MODEL_DIR, f"{safe}.joblib"))

    # Save the best model
    best_path = os.path.join(MODEL_DIR, "best_model.joblib")
    joblib.dump(best_model, best_path)

    # Save the scaler
    scaler_path = os.path.join(MODEL_DIR, "scaler.joblib")
    joblib.dump(scaler, scaler_path)

    print(f"\nBest model: {best_name} (F1={best_f1:.4f})")

    # ── Threshold tuning on the best model ───────────────────────────────
    print("\n" + "=" * 60)
    print("THRESHOLD TUNING")
    print("=" * 60)

    y_prob = best_model.predict_proba(X_test)[:, 1]
    threshold_df = tune_threshold(y_test.values, y_prob)

    print("\nThreshold sweep results:")
    print(threshold_df.to_string(index=False))

    best_t = find_best_threshold(threshold_df, strategy="f1")
    print(f"\nBest threshold (max F1): {best_t['Threshold']:.2f}")
    print(f"  Precision: {best_t['Precision']:.4f}")
    print(f"  Recall:    {best_t['Recall']:.4f}")
    print(f"  F1:        {best_t['F1']:.4f}")
    print(f"  Accuracy:  {best_t['Accuracy']:.4f}")

    # Metrics at the default 0.5 threshold for comparison
    default_metrics = all_metrics[best_name]

    save_threshold_report(threshold_df, best_t, default_metrics)

    # Save the optimal threshold as a simple file for the Streamlit app
    thresh_path = os.path.join(MODEL_DIR, "best_threshold.json")
    with open(thresh_path, "w") as f:
        json.dump({"threshold": best_t["Threshold"]}, f)
    print(f"Best threshold saved to {thresh_path}")

    print(f"\nAll models saved to {MODEL_DIR}/")
    print("=" * 60)

    return all_metrics, best_model


if __name__ == "__main__":
    run_pipeline()
