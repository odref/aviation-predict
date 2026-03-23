"""
streamlit_app.py
----------------
Full BI dashboard for the Flight Delay Prediction system.

Sections:
  1. KPI summary cards
  2. Exploratory BI charts (monthly trend, carrier, airport, heatmap, weather)
  3. Model comparison (3 classifiers)
  4. Confusion matrices
  5. Feature importance
  6. Single-flight delay predictor

Run with:
    streamlit run app/streamlit_app.py
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.features import FEATURE_COLS, TARGET_COL
from src.visualize import (
    plot_delay_rate_by_month,
    plot_delay_rate_by_carrier,
    plot_delay_rate_by_airport,
    plot_delay_heatmap,
    plot_weather_vs_delay,
    plot_confusion_matrix,
    plot_model_comparison,
    plot_feature_importance,
    plot_threshold_tuning,
)

PROJECT_ROOT = os.path.join(os.path.dirname(__file__), "..")
FEATURED_PATH = os.path.join(PROJECT_ROOT, "outputs", "featured_flight_data.csv")
REPORT_PATH = os.path.join(PROJECT_ROOT, "outputs", "evaluation_report.json")
THRESHOLD_REPORT_PATH = os.path.join(PROJECT_ROOT, "outputs", "threshold_report.json")
BEST_THRESHOLD_PATH = os.path.join(PROJECT_ROOT, "models", "best_threshold.json")
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(page_title="Flight Delay BI Dashboard", page_icon="✈️", layout="wide")

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; }
    [data-testid="stMetric"] {
        background-color: #f8f9fb;
        border: 1px solid #e6e9ef;
        border-radius: 8px;
        padding: 12px 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("✈️ Flight Delay Prediction — BI Dashboard")
st.caption("Strategic Information System Development — Master's Course Project")

# ─────────────────────────────────────────────────────────────────────────────
# Load data
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_data(show_spinner="Loading data ...")
def load_data():
    return pd.read_csv(FEATURED_PATH)

@st.cache_data(show_spinner="Loading evaluation report ...")
def load_report():
    with open(REPORT_PATH) as f:
        return json.load(f)

try:
    df = load_data()
except FileNotFoundError:
    st.error("Featured dataset not found. Run the pipeline first:\n\n"
             "```\npython -m src.preprocess\npython -m src.features\npython -m src.train\n```")
    st.stop()

# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────

st.sidebar.image("https://img.icons8.com/fluency/96/airplane-take-off.png", width=80)
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", [
    "Overview & KPIs",
    "Exploratory Analysis",
    "Model Performance",
    "Threshold Tuning",
    "Predict a Flight",
])

st.sidebar.divider()
st.sidebar.markdown(f"**Dataset:** {len(df):,} flights")
st.sidebar.markdown(f"**Features:** {len(FEATURE_COLS)}")
st.sidebar.markdown(f"**Target:** `{TARGET_COL}`")

# ═════════════════════════════════════════════════════════════════════════════
# PAGE 1 — Overview & KPIs
# ═════════════════════════════════════════════════════════════════════════════

if page == "Overview & KPIs":

    st.header("Key Performance Indicators")

    total = len(df)
    delayed = df[TARGET_COL].sum()
    on_time = total - delayed
    delay_rate = delayed / total * 100

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Flights", f"{total:,}")
    k2.metric("Delayed Flights", f"{delayed:,}")
    k3.metric("On-Time Flights", f"{on_time:,}")
    k4.metric("Delay Rate", f"{delay_rate:.1f}%")

    st.divider()

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Flights by Carrier")
        carrier_counts = df["CARRIER_NAME"].value_counts()
        st.bar_chart(carrier_counts)
    with c2:
        st.subheader("Flights by Airport")
        airport_counts = df["DEPARTING_AIRPORT"].value_counts()
        st.bar_chart(airport_counts)

    st.divider()

    st.subheader("Dataset Summary")
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Months covered:** January – June")
        st.markdown(f"**Airports:** {df['DEPARTING_AIRPORT'].nunique()}")
        st.markdown(f"**Airlines:** {df['CARRIER_NAME'].nunique()}")
    with col_b:
        st.markdown(f"**Features engineered:** {len(FEATURE_COLS)}")
        st.markdown("**Time-series features:** Rolling delay rates (airport & carrier)")
        st.markdown("**Split strategy:** Chronological (80% train / 20% test)")

# ═════════════════════════════════════════════════════════════════════════════
# PAGE 2 — Exploratory Analysis
# ═════════════════════════════════════════════════════════════════════════════

elif page == "Exploratory Analysis":

    st.header("Exploratory Data Analysis")

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Monthly Trend",
        "By Carrier",
        "By Airport",
        "Day × Hour Heatmap",
        "Weather Impact",
    ])

    with tab1:
        st.subheader("Delay Rate by Month (Time-Series Trend)")
        st.pyplot(plot_delay_rate_by_month(df, save=False))
        st.info("Delay rate rises steadily from January (18.8%) to June (28.0%), "
                "reflecting seasonal patterns — summer thunderstorms and higher traffic volume.")

    with tab2:
        st.subheader("Delay Rate by Carrier")
        st.pyplot(plot_delay_rate_by_carrier(df, save=False))

    with tab3:
        st.subheader("Delay Rate by Airport")
        st.pyplot(plot_delay_rate_by_airport(df, save=False))

    with tab4:
        st.subheader("Delay Rate by Day-of-Week & Departure Hour")
        fig = plot_delay_heatmap(df, save=False)
        if fig:
            st.pyplot(fig)
        else:
            st.warning("DEP_HOUR column not found.")

    with tab5:
        st.subheader("Weather Severity vs Delay Rate")
        fig = plot_weather_vs_delay(df, save=False)
        if fig:
            st.pyplot(fig)
        else:
            st.warning("WEATHER_SEVERITY column not found.")

# ═════════════════════════════════════════════════════════════════════════════
# PAGE 3 — Model Performance
# ═════════════════════════════════════════════════════════════════════════════

elif page == "Model Performance":

    st.header("Model Training & Evaluation")

    if not os.path.exists(REPORT_PATH):
        st.warning("No evaluation report found. Run `python -m src.train` first.")
        st.stop()

    report = load_report()

    # ── Model comparison bar chart ───────────────────────────────────────
    st.subheader("Model Comparison")
    st.pyplot(plot_model_comparison(report, save=False))

    # ── Metric cards per model ───────────────────────────────────────────
    st.subheader("Detailed Metrics")

    for model_name, metrics in report.items():
        with st.expander(f"**{model_name}**", expanded=True):
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Accuracy", f"{metrics['Accuracy']:.2%}")
            m2.metric("Precision", f"{metrics['Precision']:.2%}")
            m3.metric("Recall", f"{metrics['Recall']:.2%}")
            m4.metric("F1 Score", f"{metrics['F1']:.2%}")
            m5.metric("ROC-AUC", f"{metrics.get('ROC_AUC', 0):.2%}")

            st.pyplot(plot_confusion_matrix(metrics["Confusion_Matrix"], model_name, save=False))

    # ── Feature importance (tree models only) ────────────────────────────
    st.subheader("Feature Importance (Best Tree Model)")

    best_path = os.path.join(MODEL_DIR, "best_model.joblib")
    if os.path.exists(best_path):
        best_model = joblib.load(best_path)
        if hasattr(best_model, "feature_importances_"):
            st.pyplot(plot_feature_importance(best_model, FEATURE_COLS, top_n=15, save=False))
        else:
            st.info("The best model (Logistic Regression) does not have feature_importances_.")
    else:
        st.warning("Best model file not found.")

    # ── Business interpretation ──────────────────────────────────────────
    st.subheader("Business Interpretation")
    st.markdown("""
    **Which model should we deploy?**

    For a business-intelligence delay prediction system, **Gradient Boosting** is the
    recommended choice because:

    - **Highest F1 score** — best balance between precision (not too many false alarms)
      and recall (catching actual delays).
    - **Best ROC-AUC** — strongest overall ability to distinguish delayed from on-time flights.
    - **Handles non-linear patterns** — captures complex interactions between weather,
      airport congestion, and time-of-day that Logistic Regression cannot.

    **Why recall matters for airlines:** Missing a delay prediction (false negative) means
    passengers get no advance warning, leading to poor customer experience. A system that
    flags potential delays early lets airlines proactively rebook and reassign gates.
    """)

# ═════════════════════════════════════════════════════════════════════════════
# PAGE 4 — Threshold Tuning
# ═════════════════════════════════════════════════════════════════════════════

elif page == "Threshold Tuning":

    st.header("Threshold Tuning — Improving Recall")

    # ── Explanation ──────────────────────────────────────────────────────
    st.markdown("""
    ### Why Threshold Tuning Matters

    By default, a classifier predicts **"delayed"** when the predicted probability
    exceeds **0.50**. But this default is rarely optimal — especially when classes
    are imbalanced (22% delayed vs 78% on-time).

    **The problem with 0.50:**
    The model stays conservative. It only predicts "delayed" when it is very
    confident, so it *misses* the majority of actual delays (low recall).

    **How threshold tuning helps:**
    By **lowering the threshold** (e.g., to 0.30), the model predicts "delayed" more
    often. This catches more true delays (**recall goes up**) at the cost of some
    additional false alarms (**precision goes down**).

    ### Business Impact for Airlines

    | Scenario | Consequence | Cost |
    |---|---|---|
    | **Missed delay** (false negative) | Passengers stranded, no proactive rebooking | High — customer dissatisfaction, compensation |
    | **False alarm** (false positive) | Unnecessary preparation for a delay that doesn't happen | Low — minor operational overhead |

    Because **missing a real delay is much more costly** than a false alarm,
    lowering the threshold to boost recall is the right business decision.
    """)

    st.divider()

    # ── Threshold report ─────────────────────────────────────────────────
    if not os.path.exists(THRESHOLD_REPORT_PATH):
        st.warning("Threshold report not found. Run `python -m src.train` to generate it.")
        st.stop()

    with open(THRESHOLD_REPORT_PATH) as f:
        t_report = json.load(f)

    threshold_df = pd.DataFrame(t_report["all_thresholds"])
    best_t = t_report["best_threshold"]
    default_m = t_report["default_metrics"]
    best_m = t_report["best_metrics"]

    # ── Chart ────────────────────────────────────────────────────────────
    st.subheader("Precision / Recall / F1 vs Threshold")
    st.pyplot(plot_threshold_tuning(threshold_df, best_threshold=best_t, save=False))

    # ── Before / After comparison ────────────────────────────────────────
    st.subheader("Before vs After Tuning")

    ba1, ba2 = st.columns(2)
    with ba1:
        st.markdown("**Default Threshold (0.50)**")
        st.metric("Precision", f"{default_m['Precision']:.2%}")
        st.metric("Recall", f"{default_m['Recall']:.2%}")
        st.metric("F1", f"{default_m['F1']:.2%}")
    with ba2:
        st.markdown(f"**Tuned Threshold ({best_t:.2f})**")
        recall_delta = best_m["Recall"] - default_m["Recall"]
        f1_delta = best_m["F1"] - default_m["F1"]
        prec_delta = best_m["Precision"] - default_m["Precision"]
        st.metric("Precision", f"{best_m['Precision']:.2%}", delta=f"{prec_delta:+.2%}")
        st.metric("Recall", f"{best_m['Recall']:.2%}", delta=f"{recall_delta:+.2%}")
        st.metric("F1", f"{best_m['F1']:.2%}", delta=f"{f1_delta:+.2%}")

    st.divider()

    # ── Full table ───────────────────────────────────────────────────────
    st.subheader("All Threshold Results")
    st.dataframe(
        threshold_df.style.format({
            "Threshold": "{:.2f}",
            "Precision": "{:.2%}",
            "Recall": "{:.2%}",
            "F1": "{:.2%}",
            "Accuracy": "{:.2%}",
        }).highlight_max(subset=["F1"], color="#c8e6c9"),
        use_container_width=True,
    )

# ═════════════════════════════════════════════════════════════════════════════
# PAGE 5 — Single Flight Predictor
# ═════════════════════════════════════════════════════════════════════════════

elif page == "Predict a Flight":

    st.header("Predict Delay for a Single Flight")

    best_path = os.path.join(MODEL_DIR, "best_model.joblib")
    if not os.path.exists(best_path):
        st.warning("No trained model found. Run `python -m src.train` first.")
        st.stop()

    best_model = joblib.load(best_path)

    # Load the tuned threshold (fall back to 0.5 if not available)
    tuned_threshold = 0.50
    if os.path.exists(BEST_THRESHOLD_PATH):
        with open(BEST_THRESHOLD_PATH) as f:
            tuned_threshold = json.load(f).get("threshold", 0.50)

    st.info(f"Using tuned classification threshold: **{tuned_threshold:.2f}** "
            f"(default would be 0.50)")

    with st.form("predict_form"):
        st.subheader("Flight Details")

        c1, c2, c3 = st.columns(3)
        month = c1.selectbox("Month", list(range(1, 7)),
                             format_func=lambda m: ["Jan","Feb","Mar","Apr","May","Jun"][m-1])
        day_of_week = c2.selectbox("Day of Week", list(range(1, 8)),
                                   format_func=lambda d: ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"][d-1])
        dep_hour = c3.slider("Departure Hour", 0, 23, 12)

        c4, c5 = st.columns(2)
        carrier = c4.selectbox("Airline", sorted(df["CARRIER_NAME"].unique()))
        airport = c5.selectbox("Departing Airport", sorted(df["DEPARTING_AIRPORT"].unique()))

        st.subheader("Flight Characteristics")
        c6, c7, c8 = st.columns(3)
        distance_group = c6.slider("Distance Group (1=short, 11=long)", 1, 11, 4)
        num_seats = c7.slider("Number of Seats", 50, 337, 150)
        plane_age = c8.slider("Plane Age (years)", 0, 32, 12)

        st.subheader("Weather Conditions")
        c9, c10, c11 = st.columns(3)
        prcp = c9.number_input("Precipitation (inches)", 0.0, 5.0, 0.0, step=0.1)
        tmax = c10.number_input("Max Temperature (F)", -10, 120, 70)
        awnd = c11.number_input("Avg Wind Speed (mph)", 0.0, 35.0, 8.0, step=0.5)

        submitted = st.form_submit_button("Predict Delay", use_container_width=True)

    if submitted:
        # Build a feature row with medians as defaults, then override user inputs
        median_row = df[FEATURE_COLS].median().to_dict()

        median_row.update({
            "MONTH": month,
            "DAY_OF_WEEK": day_of_week,
            "DEP_HOUR": dep_hour,
            "MONTH_SIN": np.sin(2 * np.pi * month / 12),
            "MONTH_COS": np.cos(2 * np.pi * month / 12),
            "DAY_OF_WEEK_SIN": np.sin(2 * np.pi * day_of_week / 7),
            "DAY_OF_WEEK_COS": np.cos(2 * np.pi * day_of_week / 7),
            "DEP_HOUR_SIN": np.sin(2 * np.pi * dep_hour / 24),
            "DEP_HOUR_COS": np.cos(2 * np.pi * dep_hour / 24),
            "DISTANCE_GROUP": distance_group,
            "NUMBER_OF_SEATS": num_seats,
            "PLANE_AGE": plane_age,
            "PRCP": prcp,
            "TMAX": tmax,
            "AWND": awnd,
        })

        # Look up carrier and airport codes from the dataset
        carrier_map = df.drop_duplicates("CARRIER_NAME").set_index("CARRIER_NAME")["CARRIER_NAME_CODE"]
        airport_map = df.drop_duplicates("DEPARTING_AIRPORT").set_index("DEPARTING_AIRPORT")["DEPARTING_AIRPORT_CODE"]
        median_row["CARRIER_NAME_CODE"] = carrier_map.get(carrier, 0)
        median_row["DEPARTING_AIRPORT_CODE"] = airport_map.get(airport, 0)

        # Weather severity
        prcp_max = df["PRCP"].max() if df["PRCP"].max() > 0 else 1
        awnd_max = df["AWND"].max() if df["AWND"].max() > 0 else 1
        median_row["WEATHER_SEVERITY"] = (prcp / prcp_max + awnd / awnd_max) / 4.0

        input_df = pd.DataFrame([median_row])[FEATURE_COLS]

        prob = None
        if hasattr(best_model, "predict_proba"):
            prob = best_model.predict_proba(input_df)[0][1]
            prediction = int(prob >= tuned_threshold)
        else:
            prediction = best_model.predict(input_df)[0]

        st.divider()
        if prediction == 1:
            st.error(f"**DELAYED** — The model predicts this flight will likely be delayed (>15 min)."
                     + (f"  Delay probability: **{prob:.1%}**" if prob is not None else ""))
        else:
            st.success(f"**ON TIME** — The model predicts this flight will depart on schedule."
                       + (f"  Delay probability: **{prob:.1%}**" if prob is not None else ""))

# ─────────────────────────────────────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────────────────────────────────────

st.sidebar.divider()
st.sidebar.caption("Strategic Information System Development\nMaster's Course Project — 2026")
