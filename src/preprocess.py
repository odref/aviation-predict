"""
preprocess.py
-------------
Clean and prepare the reduced flight-delay dataset for modelling.

Input :  outputs/reduced_flight_data.csv   (224 751 rows, 27 columns)
Output:  outputs/processed_flight_data.csv

Steps
-----
1. Parse departure hour from the DEP_TIME_BLK string ("0800-0859" -> 8)
2. Create IS_CONNECTING flag from PREVIOUS_AIRPORT
3. Drop columns that are redundant or not useful for modelling
4. Verify no missing values remain
5. Sort by TIME_INDEX to guarantee chronological order

Usage:
    python -m src.preprocess
"""

import os
import pandas as pd

from src.data_loader import load_flights

PROJECT_ROOT = os.path.join(os.path.dirname(__file__), "..")
OUTPUT_PATH = os.path.join(PROJECT_ROOT, "outputs", "processed_flight_data.csv")

TARGET_COL = "DEP_DEL15"

# Columns we intentionally drop and why:
#   LATITUDE / LONGITUDE  — perfectly redundant with DEPARTING_AIRPORT (10 unique
#                            airports each have exactly one lat/lon pair)
#   TIME_INDEX            — synthetic ordering index, not a real feature; we keep
#                            it in the data for sorting but exclude from modelling
COLS_TO_DROP = ["LATITUDE", "LONGITUDE"]


def extract_dep_hour(df: pd.DataFrame) -> pd.DataFrame:
    """Parse the leading hour from DEP_TIME_BLK ('0800-0859' -> 8)."""
    df = df.copy()
    df["DEP_HOUR"] = (
        df["DEP_TIME_BLK"]
        .str.split("-")
        .str[0]
        .astype(int)
        // 100
    )
    return df


def add_connecting_flag(df: pd.DataFrame) -> pd.DataFrame:
    """Binary flag: 1 if the aircraft arrived from another airport first."""
    df = df.copy()
    df["IS_CONNECTING"] = (df["PREVIOUS_AIRPORT"] != "NONE").astype(int)
    return df


def drop_redundant(df: pd.DataFrame) -> pd.DataFrame:
    """Remove columns that duplicate information already captured elsewhere."""
    return df.drop(columns=[c for c in COLS_TO_DROP if c in df.columns])


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Run the full preprocessing pipeline."""
    initial = len(df)

    df = extract_dep_hour(df)
    df = add_connecting_flag(df)
    df = drop_redundant(df)

    # Ensure chronological order
    df = df.sort_values("TIME_INDEX").reset_index(drop=True)

    missing = df.isna().sum().sum()
    print(f"Preprocessing complete: {len(df):,} rows, {df.shape[1]} cols, {missing} missing values")
    return df


def save(df: pd.DataFrame, path: str = OUTPUT_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    size_mb = os.path.getsize(path) / (1024 * 1024)
    print(f"Saved to {path} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    print("=" * 60)
    print("PREPROCESSING PIPELINE")
    print("=" * 60)
    raw = load_flights()
    processed = preprocess(raw)

    print(f"\nColumn list ({processed.shape[1]}):")
    for col in processed.columns:
        print(f"  {col:40s}  {str(processed[col].dtype)}")

    print(f"\nTarget distribution:")
    print(processed[TARGET_COL].value_counts())

    save(processed)
