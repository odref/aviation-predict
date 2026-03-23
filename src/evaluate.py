"""
evaluate.py
-----------
Classification metrics and threshold tuning for the flight delay models.

Computes: accuracy, precision, recall, F1, ROC-AUC, confusion matrix.
Includes threshold tuning to improve recall on the minority class (delayed).
Saves JSON reports for the Streamlit dashboard.
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray = None) -> dict:
    """Return a dictionary of classification metrics."""
    metrics = {
        "Accuracy": round(accuracy_score(y_true, y_pred), 4),
        "Precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "Recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "F1": round(f1_score(y_true, y_pred, zero_division=0), 4),
    }
    if y_prob is not None:
        metrics["ROC_AUC"] = round(roc_auc_score(y_true, y_prob), 4)

    metrics["Confusion_Matrix"] = confusion_matrix(y_true, y_pred).tolist()
    return metrics


def evaluate_model(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str = "Model",
) -> dict:
    """Predict on test data, print metrics, and return them."""
    y_pred = model.predict(X_test)

    y_prob = None
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]

    metrics = compute_metrics(y_test.values, y_pred, y_prob)

    print(f"\n--- {model_name} ---")
    for k, v in metrics.items():
        if k != "Confusion_Matrix":
            print(f"  {k:12s}: {v}")
    cm = metrics["Confusion_Matrix"]
    print(f"  Confusion Matrix:")
    print(f"    TN={cm[0][0]:,}  FP={cm[0][1]:,}")
    print(f"    FN={cm[1][0]:,}  TP={cm[1][1]:,}")

    return metrics


# ── Threshold tuning ─────────────────────────────────────────────────────────

def tune_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: np.ndarray = None,
) -> pd.DataFrame:
    """
    Evaluate precision, recall, F1, and accuracy at every candidate threshold.

    By default a classifier uses 0.5: if P(delayed) >= 0.5 → predict delayed.
    Lowering the threshold makes the model predict "delayed" more often, which
    increases recall (catches more true delays) at the cost of precision (more
    false alarms).  This function sweeps thresholds so we can pick the one that
    best suits the business need.

    Returns a DataFrame with columns: Threshold, Precision, Recall, F1, Accuracy.
    """
    if thresholds is None:
        thresholds = np.arange(0.10, 0.91, 0.05)

    rows = []
    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        rows.append({
            "Threshold": round(t, 2),
            "Precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
            "Recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
            "F1": round(f1_score(y_true, y_pred, zero_division=0), 4),
            "Accuracy": round(accuracy_score(y_true, y_pred), 4),
        })

    return pd.DataFrame(rows)


def find_best_threshold(threshold_df: pd.DataFrame, strategy: str = "f1") -> dict:
    """
    Pick the optimal threshold according to the chosen strategy.

    Strategies:
      "f1"     — maximise the F1 score (balanced precision/recall).
      "recall" — pick the lowest threshold where precision >= 0.30
                 (aggressive: catch as many delays as possible while keeping
                 at least 30% precision so the system stays credible).
    """
    if strategy == "recall":
        viable = threshold_df[threshold_df["Precision"] >= 0.30]
        if viable.empty:
            best_row = threshold_df.loc[threshold_df["F1"].idxmax()]
        else:
            best_row = viable.loc[viable["Recall"].idxmax()]
    else:
        best_row = threshold_df.loc[threshold_df["F1"].idxmax()]

    return best_row.to_dict()


def save_threshold_report(
    threshold_df: pd.DataFrame,
    best: dict,
    default_metrics: dict,
    filename: str = "threshold_report.json",
):
    """Save the full threshold sweep and the chosen optimum to JSON."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    report = {
        "default_threshold": 0.50,
        "default_metrics": {
            k: default_metrics[k] for k in ["Precision", "Recall", "F1", "Accuracy"]
        },
        "best_threshold": best["Threshold"],
        "best_metrics": {
            k: best[k] for k in ["Precision", "Recall", "F1", "Accuracy"]
        },
        "all_thresholds": threshold_df.to_dict(orient="records"),
    }
    path = os.path.join(OUTPUT_DIR, filename)
    with open(path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Threshold report saved to {path}")
    return report


def save_report(all_metrics: dict, filename: str = "evaluation_report.json"):
    """Save metrics for all models to a single JSON file."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, filename)
    with open(path, "w") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"\nReport saved to {path}")
