"""
features.py
-----------
Time-series-aware feature engineering for flight delay classification.

Input :  outputs/processed_flight_data.csv
Output:  outputs/featured_flight_data.csv

SAFE FEATURES (used)
====================
Cyclical time encoding     — sin/cos transforms of MONTH, DAY_OF_WEEK, DEP_HOUR.
                              These let the model understand that month 12 is close
                              to month 1 and hour 23 is close to hour 0.

Label encoding             — numeric codes for CARRIER_NAME and DEPARTING_AIRPORT.

Airport rolling delay rate — within each airport, a rolling mean of DEP_DEL15 over
                              the PREVIOUS N flights (shifted by 1 so the current
                              row is never included).  This is the core time-series
                              feature: "has this airport been experiencing delays
                              recently?"  It is safe because only past information
                              is used.

Carrier rolling delay rate — same idea, grouped by carrier instead of airport.

Weather severity score     — composite of PRCP, SNOW, SNWD, AWND, normalised and
                              summed.  Bad weather is a known delay driver.

UNSAFE / AVOIDED FEATURES
==========================
- Using DEP_DEL15 of the CURRENT row in any calculation  -> direct target leakage.
- Rolling features without shift(1)                       -> includes current row.
- ARR_DELAY or any arrival-time column                    -> not available at
                                                             departure time.
- Future months in rolling windows                        -> temporal leakage.

Usage:
    python -m src.features
"""

import os
import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.join(os.path.dirname(__file__), "..")
INPUT_PATH = os.path.join(PROJECT_ROOT, "outputs", "processed_flight_data.csv")
OUTPUT_PATH = os.path.join(PROJECT_ROOT, "outputs", "featured_flight_data.csv")

TARGET_COL = "DEP_DEL15"

ROLLING_WINDOW = 50  # number of previous flights to average


# ── Cyclical time encoding ───────────────────────────────────────────────────

def add_cyclical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Sin / cos encoding for periodic time columns."""
    df = df.copy()
    for col, period in [("MONTH", 12), ("DAY_OF_WEEK", 7), ("DEP_HOUR", 24)]:
        df[f"{col}_SIN"] = np.sin(2 * np.pi * df[col] / period)
        df[f"{col}_COS"] = np.cos(2 * np.pi * df[col] / period)
    return df


# ── Categorical encoding ────────────────────────────────────────────────────

def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """Label-encode categorical columns into integer codes."""
    df = df.copy()
    for col in ["CARRIER_NAME", "DEPARTING_AIRPORT", "DEP_TIME_BLK"]:
        df[f"{col}_CODE"] = df[col].astype("category").cat.codes
    return df


# ── Time-series lag features ────────────────────────────────────────────────

def add_rolling_delay_rates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Per-airport and per-carrier rolling delay rate using ONLY past flights.

    The .shift(1) ensures the current row's target is never included,
    preventing target leakage.
    """
    df = df.copy()

    # Airport-level rolling delay rate
    df["AIRPORT_DELAY_RATE_ROLL"] = (
        df.groupby("DEPARTING_AIRPORT")[TARGET_COL]
        .transform(
            lambda s: s.shift(1).rolling(ROLLING_WINDOW, min_periods=1).mean()
        )
    )

    # Carrier-level rolling delay rate
    df["CARRIER_DELAY_RATE_ROLL"] = (
        df.groupby("CARRIER_NAME")[TARGET_COL]
        .transform(
            lambda s: s.shift(1).rolling(ROLLING_WINDOW, min_periods=1).mean()
        )
    )

    # Fill the very first row of each group (no history) with global mean
    global_rate = df[TARGET_COL].mean()
    df["AIRPORT_DELAY_RATE_ROLL"] = df["AIRPORT_DELAY_RATE_ROLL"].fillna(global_rate)
    df["CARRIER_DELAY_RATE_ROLL"] = df["CARRIER_DELAY_RATE_ROLL"].fillna(global_rate)

    return df


# ── Weather composite ───────────────────────────────────────────────────────

def add_weather_severity(df: pd.DataFrame) -> pd.DataFrame:
    """Combine weather indicators into a single severity score."""
    df = df.copy()
    weather_cols = ["PRCP", "SNOW", "SNWD", "AWND"]
    for col in weather_cols:
        col_max = df[col].max()
        if col_max > 0:
            df[f"{col}_NORM"] = df[col] / col_max
        else:
            df[f"{col}_NORM"] = 0.0

    df["WEATHER_SEVERITY"] = (
        df["PRCP_NORM"] + df["SNOW_NORM"] + df["SNWD_NORM"] + df["AWND_NORM"]
    ) / 4.0

    df = df.drop(columns=[f"{c}_NORM" for c in weather_cols])
    return df


# ── Feature list ────────────────────────────────────────────────────────────

FEATURE_COLS = [
    # Original numerical features
    "DISTANCE_GROUP",
    "SEGMENT_NUMBER",
    "CONCURRENT_FLIGHTS",
    "NUMBER_OF_SEATS",
    "AIRPORT_FLIGHTS_MONTH",
    "AIRLINE_FLIGHTS_MONTH",
    "AIRLINE_AIRPORT_FLIGHTS_MONTH",
    "AVG_MONTHLY_PASS_AIRPORT",
    "AVG_MONTHLY_PASS_AIRLINE",
    "FLT_ATTENDANTS_PER_PASS",
    "GROUND_SERV_PER_PASS",
    "PLANE_AGE",
    # Weather
    "PRCP",
    "SNOW",
    "SNWD",
    "TMAX",
    "AWND",
    "WEATHER_SEVERITY",
    # Time (raw + cyclical)
    "MONTH",
    "DAY_OF_WEEK",
    "DEP_HOUR",
    "MONTH_SIN",
    "MONTH_COS",
    "DAY_OF_WEEK_SIN",
    "DAY_OF_WEEK_COS",
    "DEP_HOUR_SIN",
    "DEP_HOUR_COS",
    # Categorical codes
    "CARRIER_NAME_CODE",
    "DEPARTING_AIRPORT_CODE",
    "DEP_TIME_BLK_CODE",
    # Binary
    "IS_CONNECTING",
    # Time-series rolling features
    "AIRPORT_DELAY_RATE_ROLL",
    "CARRIER_DELAY_RATE_ROLL",
]


# ── Pipeline ────────────────────────────────────────────────────────────────

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Run the full feature engineering pipeline."""
    df = add_cyclical_features(df)
    df = encode_categoricals(df)
    df = add_rolling_delay_rates(df)
    df = add_weather_severity(df)

    missing = df[FEATURE_COLS].isna().sum().sum()
    print(f"Feature engineering complete: {len(FEATURE_COLS)} features, {missing} missing values")
    return df


def save(df: pd.DataFrame, path: str = OUTPUT_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    size_mb = os.path.getsize(path) / (1024 * 1024)
    print(f"Saved to {path} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    print("=" * 60)
    print("FEATURE ENGINEERING PIPELINE")
    print("=" * 60)
    df = pd.read_csv(INPUT_PATH)
    df = build_features(df)

    print(f"\nFeature columns ({len(FEATURE_COLS)}):")
    for col in FEATURE_COLS:
        print(f"  {col:35s}  min={df[col].min():.4f}  max={df[col].max():.4f}")

    save(df)
