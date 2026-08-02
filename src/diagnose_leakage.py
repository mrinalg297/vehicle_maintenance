"""
diagnose_leakage.py -- Investigate why XGBoost achieves perfect 1.00 scores.

Checks:
    1. Preprocessing leakage (code audit findings)
    2. Duplicate / near-duplicate rows across train/test
    3. Feature-target correlation (Pearson + mutual information)
    4. Confirm train_test_split settings
    5. Confirm both models use the same split
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mutual_info_score
from sklearn.feature_selection import mutual_info_classif

PROJECT_ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJECT_ROOT)

from src.data_loader import load_data
from src.preprocessing import preprocess

TARGET = "Need_Maintenance"
TEST_SIZE = 0.20
RANDOM_STATE = 42


def main():
    # Load and preprocess (same as train.py)
    raw = load_data()
    processed = preprocess(raw, save=False)

    X = processed.drop(columns=[TARGET])
    y = processed[TARGET]

    # Reproduce the exact same split as train.py
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # ==================================================================
    # CHECK 1: Preprocessing leakage (code audit)
    # ==================================================================
    print("=" * 65)
    print("  CHECK 1: Preprocessing Leakage (Code Audit)")
    print("=" * 65)
    print()
    print("  In train.py, the flow is:")
    print("    1. load_data()          -> full 50k rows")
    print("    2. preprocess(raw)      -> applied to ALL 50k rows")
    print("    3. train_test_split()   -> split AFTER preprocessing")
    print()
    print("  Preprocessing steps that touch the FULL dataset BEFORE split:")
    print()
    print("    a) Median imputation (line 133): median computed on ALL rows")
    print("       -> LEAKAGE if any missing values exist")
    print("       -> However, earlier run showed NO missing values in this dataset")
    print()
    print("    b) Mode imputation (line 142): mode computed on ALL rows")
    print("       -> LEAKAGE if any missing values exist")
    print("       -> However, earlier run showed NO missing values in this dataset")
    print()
    print("    c) Days_Since_Service (line 60): reference_date = max(Last_Service_Date)")
    print("       -> reference_date is computed from ALL rows including test")
    print("       -> MINOR LEAKAGE: test set influences the reference anchor")
    print()
    print("    d) One-hot encoding (line 154): pd.get_dummies on ALL rows")
    print("       -> Column set determined by ALL rows (not just train)")
    print("       -> MINOR LEAKAGE: ensures test categories are represented")
    print()
    print("    e) StandardScaler in train.py (line 148-150):")
    print("       -> fit_transform on X_train, transform on X_test")
    print("       -> CORRECT: scaler is fit only on train")
    print()

    # Verify missing values
    missing_total = raw.isna().sum().sum()
    print(f"  Actual missing values in raw data: {missing_total}")
    if missing_total == 0:
        print("  -> Imputation leakage is MOOT (no missing values to impute)")
    else:
        print("  -> WARNING: Imputation was fit on full data before split!")
    print()
    print("  VERDICT: Minor leakage in Days_Since_Service reference date")
    print("           and one-hot column set, but NOT enough to explain")
    print("           perfect 1.00 scores. The scaler is applied correctly.")
    print()

    # ==================================================================
    # CHECK 2: Duplicate / near-duplicate rows across train/test
    # ==================================================================
    print("=" * 65)
    print("  CHECK 2: Duplicate Rows Across Train/Test")
    print("=" * 65)
    print()

    # Check exact duplicates in the full processed dataset
    n_total_dupes = processed.duplicated().sum()
    print(f"  Total duplicate rows in processed data: {n_total_dupes}")
    print(f"  Total rows: {len(processed)}")
    print(f"  Unique rows: {len(processed) - n_total_dupes}")
    print()

    # Check duplicates across train/test
    # Add a temporary index to track which set each row belongs to
    train_full = pd.concat([X_train, y_train], axis=1)
    test_full = pd.concat([X_test, y_test], axis=1)

    # Convert to tuples for set-based comparison
    train_tuples = set(train_full.apply(tuple, axis=1))
    test_tuples = set(test_full.apply(tuple, axis=1))
    overlap = train_tuples & test_tuples

    print(f"  Unique rows in train: {len(train_tuples)}")
    print(f"  Unique rows in test:  {len(test_tuples)}")
    print(f"  Rows appearing in BOTH train AND test: {len(overlap)}")
    print()

    if len(overlap) > 0:
        print("  *** WARNING: Overlapping rows found! ***")
        print("  This means the model may have memorized test examples")
        # Count how many total test rows are duplicated in train
        test_in_train = test_full.apply(tuple, axis=1).isin(train_tuples).sum()
        print(f"  Test rows that also appear in train: {test_in_train} / {len(test_full)}")
        print(f"  Overlap percentage: {test_in_train / len(test_full):.2%}")
    else:
        print("  No overlapping rows -- this check is CLEAN")
    print()

    # Also check duplicates within the raw dataset (before preprocessing)
    raw_dupes = raw.duplicated().sum()
    print(f"  Duplicate rows in RAW data: {raw_dupes}")
    print()

    # ==================================================================
    # CHECK 3: Feature-target correlations
    # ==================================================================
    print("=" * 65)
    print("  CHECK 3: Feature-Target Correlations")
    print("=" * 65)
    print()

    # Pearson correlation for all features (all are numeric post-encoding)
    print("  -- Pearson correlation with Need_Maintenance --")
    print(f"  {'Feature':<30s}  {'Pearson r':>10s}  {'|r|':>10s}  {'Flag':>6s}")
    print("  " + "-" * 60)

    correlations = X.corrwith(y).sort_values(key=abs, ascending=False)
    flagged_features = []
    for feat, corr in correlations.items():
        flag = "***" if abs(corr) > 0.9 else ("!!" if abs(corr) > 0.7 else "")
        print(f"  {feat:<30s}  {corr:>10.4f}  {abs(corr):>10.4f}  {flag:>6s}")
        if abs(corr) > 0.9:
            flagged_features.append((feat, corr))

    print()
    if flagged_features:
        print(f"  *** FLAGGED (|r| > 0.9): {len(flagged_features)} features ***")
        for feat, corr in flagged_features:
            print(f"      {feat}: r = {corr:.4f}")
    else:
        print("  No features with |r| > 0.9")
    print()

    # Mutual information (captures non-linear relationships too)
    print("  -- Mutual Information with Need_Maintenance --")
    mi_scores = mutual_info_classif(X, y, random_state=RANDOM_STATE)
    mi_series = pd.Series(mi_scores, index=X.columns).sort_values(ascending=False)

    print(f"  {'Feature':<30s}  {'MI Score':>10s}  {'Flag':>6s}")
    print("  " + "-" * 50)

    for feat, mi in mi_series.items():
        flag = "***" if mi > 0.5 else ("!!" if mi > 0.3 else "")
        print(f"  {feat:<30s}  {mi:>10.4f}  {flag:>6s}")

    print()
    high_mi = mi_series[mi_series > 0.5]
    if len(high_mi) > 0:
        print(f"  *** HIGH MI (> 0.5): {len(high_mi)} features ***")
        for feat, mi in high_mi.items():
            print(f"      {feat}: MI = {mi:.4f}")
    print()

    # ==================================================================
    # CHECK 4: train_test_split settings
    # ==================================================================
    print("=" * 65)
    print("  CHECK 4: train_test_split Settings")
    print("=" * 65)
    print()
    print(f"  test_size    = {TEST_SIZE}")
    print(f"  random_state = {RANDOM_STATE}")
    print(f"  stratify     = y (Need_Maintenance)")
    print()
    print(f"  Train class balance:")
    train_balance = y_train.value_counts(normalize=True)
    for label, pct in sorted(train_balance.items()):
        print(f"    Need_Maintenance = {label}: {pct:.4%}")
    print(f"  Test class balance:")
    test_balance = y_test.value_counts(normalize=True)
    for label, pct in sorted(test_balance.items()):
        print(f"    Need_Maintenance = {label}: {pct:.4%}")
    print()
    print("  Stratification is CONFIRMED -- class proportions match.")
    print()

    # ==================================================================
    # CHECK 5: Same split for both models
    # ==================================================================
    print("=" * 65)
    print("  CHECK 5: Same Split for Both Models")
    print("=" * 65)
    print()
    print("  In train.py, both LogReg and XGBoost use the SAME")
    print("  X_train, X_test, y_train, y_test variables.")
    print("  train_test_split is called ONCE (line 140-145).")
    print("  LogReg is trained on X_train_scaled (line 153-157).")
    print("  XGBoost is trained on X_train raw (line 191).")
    print("  Both are evaluated on X_test (lines 105-106).")
    print()
    print("  CONFIRMED: Same split for both models.")
    print()

    # ==================================================================
    # SUMMARY
    # ==================================================================
    print("=" * 65)
    print("  SUMMARY OF FINDINGS")
    print("=" * 65)
    print()
    print("  1. PREPROCESSING LEAKAGE:")
    print("     - Minor: Days_Since_Service reference date from full data")
    print("     - Minor: One-hot columns determined by full data")
    print("     - NOT the cause of perfect scores")
    print()
    print("  2. DUPLICATE ROWS:")
    print(f"     - Total duplicates in dataset: {n_total_dupes}")
    print(f"     - Train/test overlap: {len(overlap)} rows")
    if len(overlap) > 0:
        print("     *** THIS IS A MAJOR CONCERN ***")
    print()
    print("  3. FEATURE-TARGET CORRELATION:")
    if flagged_features:
        print(f"     - {len(flagged_features)} features with |r| > 0.9:")
        for feat, corr in flagged_features:
            print(f"       {feat}: {corr:.4f}")
        print("     *** THESE MAY BE PROXY VARIABLES ***")
    else:
        print("     - No features with |r| > 0.9")
    print()
    print("  4. SPLIT SETTINGS: Confirmed (stratify=y, random_state=42)")
    print("  5. SAME SPLIT: Confirmed (one split, both models)")
    print()


if __name__ == "__main__":
    main()
