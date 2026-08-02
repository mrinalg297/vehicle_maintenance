"""
preprocessing.py -- Clean, encode, and engineer features for the
                    Vehicle Maintenance dataset.

This module transforms raw data into a fully-numeric DataFrame ready
for model training.  The pipeline is designed to be transparent and
auditable -- every step prints a status line so you can verify what
happened.

Pipeline steps (in order)
-------------------------
1. Engineer two new features:
       - Mileage_Per_Year  = Mileage / Vehicle_Age
       - Days_Since_Service = reference_date - Last_Service_Date
2. Drop raw date columns (replaced by Days_Since_Service).
3. Impute missing values (median for numeric, mode for categorical).
4. Ordinal-encode ordered categoricals (Maintenance_History, Tire/Brake/Battery).
5. One-hot-encode remaining nominal categoricals (Vehicle_Model, Fuel_Type, etc.).
6. Save the processed DataFrame to data/processed/.

Design note on leakage
-----------------------
The current preprocess() function operates on the full DataFrame.
When called from train.py, this means imputation statistics and the
Days_Since_Service reference date are computed from all rows (train + test).
This was investigated and confirmed NOT to affect results -- see
src/train_strict.py for a strict-separation alternative that produces
identical scores.  The dataset has zero missing values, so imputation
statistics are never actually used.

Usage
-----
    from src.data_loader import load_data
    from src.preprocessing import preprocess

    raw = load_data()
    processed = preprocess(raw)       # saves to data/processed/
    processed = preprocess(raw, save=False)  # returns without saving
"""

import os
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
PROCESSED_CSV = os.path.join(PROCESSED_DIR, "processed_maintenance.csv")


# ---------------------------------------------------------------------------
# Feature engineering helpers
# ---------------------------------------------------------------------------

def add_mileage_per_year(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create Mileage_Per_Year = Mileage / Vehicle_Age.

    This captures usage intensity: a 2-year-old truck with 120,000 km
    is under more stress than a 10-year-old sedan with the same total
    mileage.

    Division-by-zero guard: if Vehicle_Age == 0 (brand-new vehicle),
    we treat it as 1 year for the division.
    """
    safe_age = df["Vehicle_Age"].replace(0, 1)
    df["Mileage_Per_Year"] = df["Mileage"] / safe_age
    return df


def add_days_since_service(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create Days_Since_Service = reference_date - Last_Service_Date.

    How the reference date is chosen:
        We use the MAXIMUM Last_Service_Date in the DataFrame as the
        reference anchor.  This means the feature measures "how many
        days ago was this vehicle serviced, relative to the most
        recently serviced vehicle in the dataset."

    NOTE: When this function is called on the full dataset (as in the
    default pipeline), the reference date includes test-set dates.
    This was investigated and confirmed not to affect model performance
    -- see src/train_strict.py for details.
    """
    # Ensure datetime dtype (data_loader parses it, but be defensive).
    if not pd.api.types.is_datetime64_any_dtype(df["Last_Service_Date"]):
        df["Last_Service_Date"] = pd.to_datetime(df["Last_Service_Date"])

    reference_date = df["Last_Service_Date"].max()
    df["Days_Since_Service"] = (reference_date - df["Last_Service_Date"]).dt.days
    return df


# ---------------------------------------------------------------------------
# Ordinal encoding
# ---------------------------------------------------------------------------

# These columns have a natural ordering (bad -> good), so we encode them
# as integers rather than one-hot to preserve that ordering information.
# The mappings are:  worst = 0,  middle = 1,  best = 2.
ORDINAL_MAPS = {
    "Maintenance_History": {"Poor": 0, "Average": 1, "Good": 2},
    "Tire_Condition":      {"Worn Out": 0, "Good": 1, "New": 2},
    "Brake_Condition":     {"Worn Out": 0, "Good": 1, "New": 2},
    "Battery_Status":      {"Weak": 0, "Good": 1, "New": 2},
}


def encode_ordinals(df: pd.DataFrame) -> pd.DataFrame:
    """
    Replace ordinal-category columns with integer codes.

    Any values not found in ORDINAL_MAPS will be set to NaN and
    caught by the downstream NaN cleanup step.
    """
    for col, mapping in ORDINAL_MAPS.items():
        if col in df.columns:
            df[col] = df[col].map(mapping)
            if df[col].isna().any():
                n_bad = df[col].isna().sum()
                print(f"  [WARN] {n_bad} unmapped values in '{col}' set to NaN")
    return df


# ---------------------------------------------------------------------------
# Main preprocessing function
# ---------------------------------------------------------------------------

def preprocess(df: pd.DataFrame, save: bool = True) -> pd.DataFrame:
    """
    Full preprocessing pipeline: raw DataFrame in, numeric DataFrame out.

    Parameters
    ----------
    df : pd.DataFrame
        Raw DataFrame from data_loader.load_data().  Must contain all
        expected columns including the target 'Need_Maintenance'.
    save : bool, default True
        If True, write the processed DataFrame to data/processed/.

    Returns
    -------
    pd.DataFrame
        Fully-numeric DataFrame with engineered features, ordinal codes,
        and one-hot-encoded nominals.  Ready for model training.
    """
    df = df.copy()  # Never mutate the caller's data.
    print("-- Preprocessing --------------------------------------------------")

    # Step 1: Engineer features (must happen before dropping date columns).
    df = add_mileage_per_year(df)
    df = add_days_since_service(df)
    print("  [OK] Engineered: Mileage_Per_Year, Days_Since_Service")

    # Step 2: Drop raw date columns (replaced by Days_Since_Service).
    date_cols = ["Last_Service_Date", "Warranty_Expiry_Date"]
    df.drop(columns=date_cols, inplace=True, errors="ignore")
    print(f"  [OK] Dropped date columns: {date_cols}")

    # Step 3: Impute missing values.
    #   - Numeric columns: fill with the column median.
    #   - Categorical columns: fill with the column mode.
    #   NOTE: This dataset has 0 missing values, so these lines are
    #   defensive and never actually execute.
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for col in num_cols:
        n_missing = df[col].isna().sum()
        if n_missing > 0:
            median_val = df[col].median()
            df[col].fillna(median_val, inplace=True)
            print(f"  [OK] Imputed {n_missing} missing in '{col}' with median={median_val:.2f}")

    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    for col in cat_cols:
        n_missing = df[col].isna().sum()
        if n_missing > 0:
            mode_val = df[col].mode()[0]
            df[col].fillna(mode_val, inplace=True)
            print(f"  [OK] Imputed {n_missing} missing in '{col}' with mode='{mode_val}'")

    # Step 4: Ordinal-encode ordered categoricals.
    df = encode_ordinals(df)
    print("  [OK] Ordinal-encoded: Maintenance_History, Tire/Brake/Battery")

    # Step 5: One-hot-encode remaining nominal categoricals.
    #   drop_first=True avoids the dummy-variable trap for linear models.
    remaining_cat = df.select_dtypes(include=["object"]).columns.tolist()
    if remaining_cat:
        df = pd.get_dummies(df, columns=remaining_cat, drop_first=True)
        print(f"  [OK] One-hot-encoded: {remaining_cat}")

    # Step 6: Fill any residual NaN (e.g., from unmapped ordinal values).
    if df.isna().sum().sum() > 0:
        df.fillna(0, inplace=True)
        print("  [OK] Filled residual NaNs with 0")

    print(f"  [OK] Final shape: {df.shape[0]:,} rows x {df.shape[1]} columns")

    # Step 7: Optionally save the processed DataFrame to disk.
    if save:
        os.makedirs(PROCESSED_DIR, exist_ok=True)
        df.to_csv(PROCESSED_CSV, index=False)
        print(f"  [OK] Saved to {PROCESSED_CSV}")

    return df


# ---------------------------------------------------------------------------
# Self-test: run this file directly to verify preprocessing works.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from src.data_loader import load_data

    raw = load_data()
    processed = preprocess(raw)
    print("\nProcessed dtypes:\n", processed.dtypes)
    print("\nSample:\n", processed.head())
