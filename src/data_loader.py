"""
data_loader.py -- Load and validate the raw Vehicle Maintenance dataset.

This module is the single entry point for loading the raw Kaggle CSV.
Every other module (preprocessing, training, EDA) imports load_data()
from here rather than calling pd.read_csv() directly.  This ensures:

    1. Consistent file path resolution across scripts.
    2. Schema validation -- if a column is renamed or dropped in a new
       dataset version, we fail fast with a clear error message.
    3. Date columns are parsed once at load time.

Usage
-----
    from src.data_loader import load_data
    df = load_data()                    # uses default path
    df = load_data("path/to/file.csv")  # uses custom path
"""

import os
import pandas as pd


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Path to the raw CSV, resolved relative to this file's location.
# From src/data_loader.py -> ../data/raw/vehicle_maintenance_data.csv
RAW_DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
RAW_CSV = os.path.join(RAW_DATA_DIR, "vehicle_maintenance_data.csv")

# Complete list of expected columns in the Kaggle CSV.
# If the schema changes, update this list -- it's the single source of truth.
EXPECTED_COLUMNS = [
    "Vehicle_Model",        # Categorical: Bus, Car, Motorcycle, Sedan, SUV, Truck, Van
    "Mileage",              # Numeric: total km driven
    "Maintenance_History",  # Ordinal: Poor / Average / Good
    "Reported_Issues",      # Numeric: count of issues reported by driver
    "Vehicle_Age",          # Numeric: age in years
    "Fuel_Type",            # Categorical: Diesel, Electric, Hybrid, Petrol
    "Transmission_Type",    # Categorical: Automatic, Manual
    "Engine_Size",          # Numeric: engine displacement in cc
    "Odometer_Reading",     # Numeric: current odometer value
    "Last_Service_Date",    # Date: when the vehicle was last serviced
    "Warranty_Expiry_Date", # Date: when warranty expires
    "Owner_Type",           # Categorical: First, Second, Third
    "Insurance_Premium",    # Numeric: annual premium amount
    "Service_History",      # Numeric: total number of past services
    "Accident_History",     # Numeric: total number of past accidents
    "Fuel_Efficiency",      # Numeric: km per litre
    "Tire_Condition",       # Ordinal: Worn Out / Good / New
    "Brake_Condition",      # Ordinal: Worn Out / Good / New
    "Battery_Status",       # Ordinal: Weak / Good / New
    "Need_Maintenance",     # Binary target: 0 = no, 1 = yes
]

# Columns that should be parsed as datetime objects.
DATE_COLUMNS = ["Last_Service_Date", "Warranty_Expiry_Date"]


# ---------------------------------------------------------------------------
# Main function
# ---------------------------------------------------------------------------

def load_data(filepath: str = RAW_CSV) -> pd.DataFrame:
    """
    Read the raw CSV and return a validated DataFrame.

    Parameters
    ----------
    filepath : str
        Path to the CSV file.  Defaults to data/raw/vehicle_maintenance_data.csv

    Returns
    -------
    pd.DataFrame
        DataFrame with all expected columns.  Date columns are already
        parsed as datetime64.

    Raises
    ------
    FileNotFoundError
        If the CSV file does not exist at the given path.
    ValueError
        If any of the expected columns are missing from the CSV.
    """
    # 1. Check that the file exists before attempting to read it.
    if not os.path.isfile(filepath):
        raise FileNotFoundError(
            f"Dataset not found at {filepath}.\n"
            "Place the Kaggle CSV in data/raw/ and try again."
        )

    # 2. Read the CSV with date parsing.
    df = pd.read_csv(filepath, parse_dates=DATE_COLUMNS)

    # 3. Validate that all expected columns are present.
    #    This catches schema changes early with a descriptive error.
    missing = set(EXPECTED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(
            f"Missing expected columns: {sorted(missing)}.\n"
            "Check whether the Kaggle dataset version has changed."
        )

    print(f"[OK] Loaded {len(df):,} rows x {len(df.columns)} columns from {filepath}")
    return df


# ---------------------------------------------------------------------------
# Self-test: run this file directly to verify the dataset loads correctly.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    df = load_data()
    print(df.dtypes)
    print(df.head())
