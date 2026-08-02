"""
train_strict.py -- Proof-of-concept: strictly separated preprocessing.

PURPOSE
-------
Close the leakage question with evidence.  This script:

  1. Loads raw data.
  2. Splits into train/test FIRST (on raw data, before any transformation).
  3. Fits ALL preprocessing steps (imputation, encoding, feature
     engineering) on train only, then transforms test.
  4. Trains XGBoost with the EXACT same hyperparameters as before.
  5. Prints the classification report side-by-side with the old results.
  6. Prints 10 random test rows for manual inspection.

If the scores stay identical (1.00 / 1.00), leakage is ruled out
conclusively.  If they drop, the old pipeline had leakage.
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)
from xgboost import XGBClassifier

# -- Setup -------------------------------------------------------------------
PROJECT_ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJECT_ROOT)
from src.data_loader import load_data

TARGET = "Need_Maintenance"
TEST_SIZE = 0.20
RANDOM_STATE = 42

# Exact hyperparameters from the previous RandomizedSearchCV best run.
XGBOOST_PARAMS = {
    "max_depth": 5,
    "learning_rate": 0.01,
    "n_estimators": 500,
    "scale_pos_weight": 1.0,
    "subsample": 0.7,
    "colsample_bytree": 0.8,
    "objective": "binary:logistic",
    "eval_metric": "auc",
    "random_state": RANDOM_STATE,
    "tree_method": "hist",
}


# ===========================================================================
# STEP-BY-STEP PREPROCESSING (fit on train only)
# ===========================================================================

# Ordinal maps -- same as preprocessing.py.
ORDINAL_MAPS = {
    "Maintenance_History": {"Poor": 0, "Average": 1, "Good": 2},
    "Tire_Condition":      {"Worn Out": 0, "Good": 1, "New": 2},
    "Brake_Condition":     {"Worn Out": 0, "Good": 1, "New": 2},
    "Battery_Status":      {"Weak": 0, "Good": 1, "New": 2},
}


def preprocess_strict(df_train_raw, df_test_raw):
    """
    Preprocess train and test sets with STRICT separation.

    Every statistic (median, mode, reference date, category set) is
    computed from df_train_raw only, then applied to both.

    Returns
    -------
    (X_train, y_train, X_test, y_test) -- all fully numeric DataFrames.
    """
    train = df_train_raw.copy()
    test = df_test_raw.copy()

    print("=" * 65)
    print("  STRICT PREPROCESSING (fit on train only)")
    print("=" * 65)

    # ----- 1. Separate target BEFORE any transformation ---------------------
    y_train = train[TARGET].copy()
    y_test = test[TARGET].copy()
    train.drop(columns=[TARGET], inplace=True)
    test.drop(columns=[TARGET], inplace=True)

    # ----- 2. Days_Since_Service --------------------------------------------
    # CRITICAL: reference_date is computed from TRAIN ONLY.
    print("\n  [Days_Since_Service]")
    for df_name, df in [("train", train), ("test", test)]:
        if not pd.api.types.is_datetime64_any_dtype(df["Last_Service_Date"]):
            df["Last_Service_Date"] = pd.to_datetime(df["Last_Service_Date"])

    train_reference_date = train["Last_Service_Date"].max()
    print(f"    Reference date (from train only): {train_reference_date}")

    train["Days_Since_Service"] = (train_reference_date - train["Last_Service_Date"]).dt.days
    test["Days_Since_Service"]  = (train_reference_date - test["Last_Service_Date"]).dt.days
    # Note: some test values may be negative if test has dates after
    # the train max -- that's correct behavior with strict separation.

    neg_days = (test["Days_Since_Service"] < 0).sum()
    print(f"    Test rows with negative Days_Since_Service: {neg_days}")
    print(f"    (These have service dates after the train-set max -- expected.)")

    # ----- 3. Mileage_Per_Year (no cross-row dependency) --------------------
    for df in [train, test]:
        safe_age = df["Vehicle_Age"].replace(0, 1)
        df["Mileage_Per_Year"] = df["Mileage"] / safe_age
    print("\n  [Mileage_Per_Year] -- row-level computation, no leakage possible")

    # ----- 4. Drop raw date columns ----------------------------------------
    date_cols = ["Last_Service_Date", "Warranty_Expiry_Date"]
    train.drop(columns=date_cols, inplace=True, errors="ignore")
    test.drop(columns=date_cols, inplace=True, errors="ignore")
    print(f"\n  Dropped date columns: {date_cols}")

    # ----- 5. Impute missing values (fit on train) --------------------------
    print("\n  [Imputation]")
    num_cols = train.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = train.select_dtypes(include=["object", "category"]).columns.tolist()

    # Compute medians/modes from TRAIN only.
    train_medians = {}
    for col in num_cols:
        n_miss_train = train[col].isna().sum()
        n_miss_test = test[col].isna().sum()
        if n_miss_train > 0 or n_miss_test > 0:
            median_val = train[col].median()  # FIT ON TRAIN
            train_medians[col] = median_val
            train[col].fillna(median_val, inplace=True)
            test[col].fillna(median_val, inplace=True)
            print(f"    {col}: imputed with train median={median_val:.2f} "
                  f"(train_miss={n_miss_train}, test_miss={n_miss_test})")

    train_modes = {}
    for col in cat_cols:
        n_miss_train = train[col].isna().sum()
        n_miss_test = test[col].isna().sum()
        if n_miss_train > 0 or n_miss_test > 0:
            mode_val = train[col].mode()[0]  # FIT ON TRAIN
            train_modes[col] = mode_val
            train[col].fillna(mode_val, inplace=True)
            test[col].fillna(mode_val, inplace=True)
            print(f"    {col}: imputed with train mode='{mode_val}' "
                  f"(train_miss={n_miss_train}, test_miss={n_miss_test})")

    if not train_medians and not train_modes:
        print("    No missing values in either set -- imputation is moot")

    # ----- 6. Ordinal encoding (deterministic maps, no fitting) -------------
    print("\n  [Ordinal Encoding]")
    for col, mapping in ORDINAL_MAPS.items():
        if col in train.columns:
            train[col] = train[col].map(mapping)
            test[col] = test[col].map(mapping)
            unmapped_train = train[col].isna().sum()
            unmapped_test = test[col].isna().sum()
            if unmapped_train > 0 or unmapped_test > 0:
                print(f"    WARNING: {col} has unmapped values "
                      f"(train={unmapped_train}, test={unmapped_test})")
            else:
                print(f"    {col}: mapped {mapping}")

    # ----- 7. One-hot encoding (categories from TRAIN only) -----------------
    print("\n  [One-Hot Encoding]")
    remaining_cat = train.select_dtypes(include=["object"]).columns.tolist()

    if remaining_cat:
        # Fit: learn the category set from TRAIN.
        train_dummies = pd.get_dummies(train, columns=remaining_cat, drop_first=True)

        # Transform: encode test with the same columns.
        test_dummies = pd.get_dummies(test, columns=remaining_cat, drop_first=True)

        # Align columns: add missing columns as 0, drop extra columns.
        train_cols = set(train_dummies.columns)
        test_cols = set(test_dummies.columns)

        missing_in_test = train_cols - test_cols
        extra_in_test = test_cols - train_cols

        for col in missing_in_test:
            test_dummies[col] = 0
        for col in extra_in_test:
            test_dummies.drop(columns=[col], inplace=True)

        # Reorder test columns to match train.
        test_dummies = test_dummies[train_dummies.columns]

        train = train_dummies
        test = test_dummies

        print(f"    Encoded: {remaining_cat}")
        if missing_in_test:
            print(f"    Columns in train but not test (added as 0): {missing_in_test}")
        if extra_in_test:
            print(f"    Columns in test but not train (dropped): {extra_in_test}")
    else:
        print("    No remaining categoricals")

    # ----- 8. Final NaN cleanup ---------------------------------------------
    train.fillna(0, inplace=True)
    test.fillna(0, inplace=True)

    print(f"\n  Final train shape: {train.shape}")
    print(f"  Final test shape:  {test.shape}")
    print(f"  Columns match: {list(train.columns) == list(test.columns)}")

    return train, y_train, test, y_test


# ===========================================================================
# MAIN
# ===========================================================================
def main():
    # -- 1. Load raw data ---------------------------------------------------
    raw = load_data()

    # -- 2. SPLIT FIRST (on raw data) ---------------------------------------
    print("\n-- Splitting RAW data BEFORE any preprocessing --------------------")
    train_raw, test_raw = train_test_split(
        raw,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=raw[TARGET],
    )
    print(f"  Train: {len(train_raw):,} rows  |  Test: {len(test_raw):,} rows")

    # -- 3. Preprocess strictly (fit on train only) -------------------------
    X_train, y_train, X_test, y_test = preprocess_strict(train_raw, test_raw)

    # -- 4. Train XGBoost with EXACT same hyperparameters -------------------
    print("\n-- Training XGBoost (same hyperparameters) ------------------------")
    model = XGBClassifier(**XGBOOST_PARAMS)
    model.fit(X_train, y_train)
    print("  [OK] Model trained")

    # -- 5. Evaluate --------------------------------------------------------
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    report = classification_report(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred).tolist()

    print("\n" + "=" * 65)
    print("  STRICT-PIPELINE RESULTS")
    print("=" * 65)
    print(f"  Accuracy : {acc:.4f}")
    print(f"  ROC AUC  : {auc:.4f}")
    print(f"\n{report}")
    print(f"  Confusion matrix:")
    print(f"    TN={cm[0][0]:,}  FP={cm[0][1]:,}")
    print(f"    FN={cm[1][0]:,}  TP={cm[1][1]:,}")

    # -- 6. Side-by-side comparison -----------------------------------------
    print("\n" + "=" * 65)
    print("  COMPARISON: Old Pipeline vs Strict Pipeline")
    print("=" * 65)

    # Old results (from metrics_comparison.json)
    old = {
        "accuracy": 1.0000, "roc_auc": 1.0000,
        "precision_0": 1.0000, "recall_0": 1.0000, "f1_0": 1.0000,
        "precision_1": 1.0000, "recall_1": 1.0000, "f1_1": 1.0000,
    }

    report_dict = classification_report(y_test, y_pred, output_dict=True)
    new = {
        "accuracy": round(acc, 4), "roc_auc": round(auc, 4),
        "precision_0": round(report_dict["0"]["precision"], 4),
        "recall_0": round(report_dict["0"]["recall"], 4),
        "f1_0": round(report_dict["0"]["f1-score"], 4),
        "precision_1": round(report_dict["1"]["precision"], 4),
        "recall_1": round(report_dict["1"]["recall"], 4),
        "f1_1": round(report_dict["1"]["f1-score"], 4),
    }

    header = f"  {'Metric':<20s} {'Old Pipeline':>14s} {'Strict Pipeline':>16s} {'Changed?':>10s}"
    print(header)
    print("  " + "-" * 62)

    for key in old:
        label = key.replace("_", " ").title()
        o = old[key]
        n = new[key]
        changed = "YES" if abs(o - n) > 0.0001 else "no"
        print(f"  {label:<20s} {o:>14.4f} {n:>16.4f} {changed:>10s}")

    # -- 7. Print 10 random test rows for manual inspection -----------------
    print("\n" + "=" * 65)
    print("  10 RANDOM TEST ROWS (for manual inspection)")
    print("=" * 65)
    print()

    # Use raw test data for readability (before encoding).
    sample_idx = test_raw.sample(n=10, random_state=RANDOM_STATE).index
    sample_raw = test_raw.loc[sample_idx].copy()
    sample_pred = model.predict(X_test.loc[sample_idx])
    sample_prob = model.predict_proba(X_test.loc[sample_idx])[:, 1]

    # Show the most interpretable columns.
    display_cols = [
        "Vehicle_Model", "Vehicle_Age", "Mileage",
        "Reported_Issues", "Brake_Condition", "Battery_Status",
        "Maintenance_History", "Service_History", "Accident_History",
        "Need_Maintenance",
    ]

    for i, (idx, row) in enumerate(sample_raw[display_cols].iterrows()):
        pred = sample_pred[i]
        prob = sample_prob[i]
        match = "CORRECT" if pred == row["Need_Maintenance"] else "WRONG"
        print(f"  Row {i+1} (idx={idx}):")
        print(f"    Vehicle: {row['Vehicle_Model']}, Age={row['Vehicle_Age']}yr, "
              f"Mileage={row['Mileage']:,}km")
        print(f"    Issues={row['Reported_Issues']}, "
              f"Brake={row['Brake_Condition']}, "
              f"Battery={row['Battery_Status']}, "
              f"Maint_Hist={row['Maintenance_History']}")
        print(f"    Services={row['Service_History']}, "
              f"Accidents={row['Accident_History']}")
        print(f"    TRUE label={int(row['Need_Maintenance'])}, "
              f"PREDICTED={pred}, prob={prob:.4f} -- {match}")
        print()


if __name__ == "__main__":
    main()
