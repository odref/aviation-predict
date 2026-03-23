"""
data_loader.py
--------------
Responsible for loading flight data from CSV files into pandas DataFrames.
Provides a single entry point so every other module reads data the same way.

By default loads the reduced dataset (outputs/reduced_flight_data.csv).
Pass a custom path to load the full or any other dataset.
"""

import os
import pandas as pd

PROJECT_ROOT = os.path.join(os.path.dirname(__file__), "..")
DEFAULT_FILE = os.path.join(PROJECT_ROOT, "outputs", "reduced_flight_data.csv")
FULL_FILE = os.path.join(PROJECT_ROOT, "full_data_flightdelay.csv")


def load_flights(filepath: str = DEFAULT_FILE) -> pd.DataFrame:
    """Read a flight CSV and return a DataFrame."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Dataset not found at {filepath}.\n"
            "Run  python -m src.reduce_dataset  first to generate the reduced dataset,\n"
            "or download the full CSV from https://www.transtats.bts.gov/"
        )

    df = pd.read_csv(filepath, low_memory=False)
    print(f"Loaded {len(df):,} rows from {os.path.basename(filepath)}")
    return df


def load_full() -> pd.DataFrame:
    """Convenience function to load the original 6.5M-row dataset."""
    return load_flights(FULL_FILE)


if __name__ == "__main__":
    df = load_flights()
    print(df.head())
    print(df.info())
