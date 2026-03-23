"""
visualize.py
------------
Business-intelligence style charts for flight delay analysis.
Designed for the actual dataset schema (DEP_DEL15 binary target).
All functions return a matplotlib Figure for use in Streamlit.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted")


# ── Exploratory / BI charts ─────────────────────────────────────────────────

def plot_delay_rate_by_month(df: pd.DataFrame, save: bool = True):
    """Bar chart of delay rate (%) per month — key time-series visual."""
    monthly = df.groupby("MONTH")["DEP_DEL15"].mean() * 100

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(monthly.index, monthly.values, color=sns.color_palette("Blues_d", len(monthly)))
    ax.set_title("Monthly Delay Rate (Time Series Trend)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Month")
    ax.set_ylabel("Delay Rate (%)")
    ax.set_xticks(monthly.index)
    ax.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun"][:len(monthly)])
    for bar, val in zip(bars, monthly.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                f"{val:.1f}%", ha="center", fontsize=10)
    plt.tight_layout()
    if save:
        fig.savefig(os.path.join(OUTPUT_DIR, "delay_rate_by_month.png"), dpi=150)
    return fig


def plot_delay_rate_by_carrier(df: pd.DataFrame, save: bool = True):
    """Horizontal bar chart of delay rate per airline."""
    carrier = df.groupby("CARRIER_NAME")["DEP_DEL15"].mean().sort_values() * 100

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = sns.color_palette("YlOrRd", len(carrier))
    ax.barh(carrier.index, carrier.values, color=colors)
    ax.set_title("Delay Rate by Carrier", fontsize=14, fontweight="bold")
    ax.set_xlabel("Delay Rate (%)")
    for i, val in enumerate(carrier.values):
        ax.text(val + 0.3, i, f"{val:.1f}%", va="center", fontsize=9)
    plt.tight_layout()
    if save:
        fig.savefig(os.path.join(OUTPUT_DIR, "delay_rate_by_carrier.png"), dpi=150)
    return fig


def plot_delay_rate_by_airport(df: pd.DataFrame, save: bool = True):
    """Horizontal bar chart of delay rate per airport."""
    airport = df.groupby("DEPARTING_AIRPORT")["DEP_DEL15"].mean().sort_values() * 100

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = sns.color_palette("coolwarm", len(airport))
    ax.barh(airport.index, airport.values, color=colors)
    ax.set_title("Delay Rate by Airport", fontsize=14, fontweight="bold")
    ax.set_xlabel("Delay Rate (%)")
    for i, val in enumerate(airport.values):
        ax.text(val + 0.3, i, f"{val:.1f}%", va="center", fontsize=9)
    plt.tight_layout()
    if save:
        fig.savefig(os.path.join(OUTPUT_DIR, "delay_rate_by_airport.png"), dpi=150)
    return fig


def plot_delay_heatmap(df: pd.DataFrame, save: bool = True):
    """Heatmap of delay rate by day-of-week x departure hour."""
    if "DEP_HOUR" not in df.columns:
        return None

    pivot = df.pivot_table(
        values="DEP_DEL15", index="DAY_OF_WEEK", columns="DEP_HOUR", aggfunc="mean"
    ) * 100

    day_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    pivot.index = [day_labels[i - 1] for i in pivot.index]

    fig, ax = plt.subplots(figsize=(14, 5))
    sns.heatmap(pivot, cmap="YlOrRd", annot=True, fmt=".0f", ax=ax, cbar_kws={"label": "%"})
    ax.set_title("Delay Rate (%) by Day of Week & Departure Hour", fontsize=14, fontweight="bold")
    ax.set_ylabel("Day of Week")
    ax.set_xlabel("Departure Hour")
    plt.tight_layout()
    if save:
        fig.savefig(os.path.join(OUTPUT_DIR, "delay_heatmap.png"), dpi=150)
    return fig


def plot_weather_vs_delay(df: pd.DataFrame, save: bool = True):
    """Scatter: weather severity vs delay rate (binned)."""
    if "WEATHER_SEVERITY" not in df.columns:
        return None

    df = df.copy()
    df["WEATHER_BIN"] = pd.cut(df["WEATHER_SEVERITY"], bins=10)
    grouped = df.groupby("WEATHER_BIN", observed=True)["DEP_DEL15"].mean() * 100

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(range(len(grouped)), grouped.values, color=sns.color_palette("Reds", len(grouped)))
    ax.set_xticks(range(len(grouped)))
    ax.set_xticklabels([f"{iv.mid:.2f}" for iv in grouped.index], rotation=45)
    ax.set_title("Delay Rate vs Weather Severity", fontsize=14, fontweight="bold")
    ax.set_xlabel("Weather Severity (binned)")
    ax.set_ylabel("Delay Rate (%)")
    plt.tight_layout()
    if save:
        fig.savefig(os.path.join(OUTPUT_DIR, "weather_vs_delay.png"), dpi=150)
    return fig


# ── Model evaluation charts ─────────────────────────────────────────────────

def plot_confusion_matrix(cm: list, model_name: str, save: bool = True):
    """Heatmap of a 2x2 confusion matrix."""
    cm_arr = np.array(cm)
    labels = ["On Time", "Delayed"]

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm_arr, annot=True, fmt=",d", cmap="Blues",
                xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=13, fontweight="bold")
    ax.set_ylabel("Actual")
    ax.set_xlabel("Predicted")
    plt.tight_layout()
    if save:
        safe = model_name.lower().replace(" ", "_")
        fig.savefig(os.path.join(OUTPUT_DIR, f"cm_{safe}.png"), dpi=150)
    return fig


def plot_model_comparison(all_metrics: dict, save: bool = True):
    """Grouped bar chart comparing models on key metrics."""
    metric_keys = ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]
    models = list(all_metrics.keys())

    data = []
    for m in models:
        for k in metric_keys:
            val = all_metrics[m].get(k, 0)
            data.append({"Model": m, "Metric": k, "Value": val})
    plot_df = pd.DataFrame(data)

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(data=plot_df, x="Metric", y="Value", hue="Model", ax=ax)
    ax.set_title("Model Comparison", fontsize=14, fontweight="bold")
    ax.set_ylim(0, 1)
    ax.legend(title="Model", loc="lower right")
    plt.tight_layout()
    if save:
        fig.savefig(os.path.join(OUTPUT_DIR, "model_comparison.png"), dpi=150)
    return fig


def plot_feature_importance(model, feature_names: list[str], top_n: int = 15, save: bool = True):
    """Horizontal bar chart of top-N feature importances."""
    importances = model.feature_importances_
    indices = np.argsort(importances)[-top_n:]

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(
        [feature_names[i] for i in indices],
        importances[indices],
        color=sns.color_palette("viridis", top_n),
    )
    ax.set_title(f"Top {top_n} Feature Importances", fontsize=14, fontweight="bold")
    ax.set_xlabel("Importance")
    plt.tight_layout()
    if save:
        fig.savefig(os.path.join(OUTPUT_DIR, "feature_importance.png"), dpi=150)
    return fig


# ── Threshold tuning chart ───────────────────────────────────────────────────

def plot_threshold_tuning(threshold_df, best_threshold: float = None, save: bool = True):
    """
    Line chart of Precision, Recall, and F1 across different thresholds.
    Optionally marks the chosen best threshold with a vertical dashed line.
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(threshold_df["Threshold"], threshold_df["Precision"],
            "o-", color="#2196F3", linewidth=2, markersize=5, label="Precision")
    ax.plot(threshold_df["Threshold"], threshold_df["Recall"],
            "s-", color="#F44336", linewidth=2, markersize=5, label="Recall")
    ax.plot(threshold_df["Threshold"], threshold_df["F1"],
            "D-", color="#4CAF50", linewidth=2, markersize=5, label="F1 Score")
    ax.plot(threshold_df["Threshold"], threshold_df["Accuracy"],
            "^-", color="#9E9E9E", linewidth=1.5, markersize=4, label="Accuracy", alpha=0.6)

    if best_threshold is not None:
        ax.axvline(x=best_threshold, color="#FF9800", linestyle="--", linewidth=2,
                   label=f"Best threshold = {best_threshold:.2f}")

    # Mark default 0.5 threshold
    ax.axvline(x=0.50, color="#888888", linestyle=":", linewidth=1.5,
               label="Default (0.50)", alpha=0.7)

    ax.set_title("Threshold Tuning — Precision / Recall / F1 Trade-off",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel("Classification Threshold", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_xlim(0.08, 0.92)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="center left", fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save:
        fig.savefig(os.path.join(OUTPUT_DIR, "threshold_tuning.png"), dpi=150)
    return fig
