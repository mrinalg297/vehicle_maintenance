"""
train.py -- Train a logistic-regression baseline AND a tuned XGBoost
            classifier, then print a side-by-side comparison of all
            metrics.

This is the main training entry point.  Running it from the project
root reproduces the full pipeline from scratch:

    python src/train.py

Pipeline flow
-------------
1. Load raw CSV via data_loader.load_data().
2. Clean and encode via preprocessing.preprocess().
3. Split into 80% train / 20% test (stratified on the target).
4. Train Logistic Regression (baseline) on scaled features.
5. Train XGBoost via RandomizedSearchCV (30 random hyperparameter
   combinations, 5-fold stratified cross-validation).
6. Evaluate both models on the same test set.
7. Print a comparison table and save all artefacts to models/.

Design notes
------------
- Both models use the SAME train/test split so results are directly
  comparable.
- LogReg uses StandardScaler (fit on train only) because it converges
  faster with normalised features.  XGBoost uses raw features because
  tree-based models are scale-invariant.
- LogReg uses class_weight="balanced" and XGBoost's search space
  includes scale_pos_weight to handle the 81/19 class imbalance.

Saved artefacts (in models/)
-----------------------------
- baseline_logreg.joblib   -- fitted LogReg model
- xgboost_tuned.joblib     -- fitted XGBoost model (best from CV)
- scaler.joblib            -- fitted StandardScaler
- feature_names.json       -- ordered list of feature column names
- metrics_comparison.json  -- all metrics for both models
"""

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------

PROJECT_ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJECT_ROOT)

from src.data_loader import load_data
from src.preprocessing import preprocess

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
LOGREG_PATH = os.path.join(MODELS_DIR, "baseline_logreg.joblib")
XGBOOST_PATH = os.path.join(MODELS_DIR, "xgboost_tuned.joblib")
SCALER_PATH = os.path.join(MODELS_DIR, "scaler.joblib")
METRICS_PATH = os.path.join(MODELS_DIR, "metrics_comparison.json")
FEATURE_NAMES_PATH = os.path.join(MODELS_DIR, "feature_names.json")

TARGET = "Need_Maintenance"
TEST_SIZE = 0.20
RANDOM_STATE = 42  # Fixed seed for reproducibility.


# ---------------------------------------------------------------------------
# Helper: evaluate a model and return a metrics dict
# ---------------------------------------------------------------------------

def evaluate_model(name, model, X_test, y_test, needs_scaling=False, scaler=None):
    """
    Compute classification metrics for a fitted model and print them.

    Parameters
    ----------
    name          : str -- human-readable model name (for the header).
    model         : fitted sklearn-compatible estimator with predict()
                    and predict_proba() methods.
    X_test        : feature matrix for the test set.
    y_test        : true labels for the test set.
    needs_scaling : bool -- if True, apply scaler.transform() to X_test
                    before prediction (used for LogReg).
    scaler        : fitted StandardScaler (required when needs_scaling=True).

    Returns
    -------
    dict with keys: accuracy, roc_auc, precision_0/1, recall_0/1,
    f1_0/1, confusion_matrix.
    """
    X = scaler.transform(X_test) if needs_scaling else X_test

    y_pred = model.predict(X)
    y_prob = model.predict_proba(X)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    report_str = classification_report(y_test, y_pred)
    report_dict = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred).tolist()

    # Print formatted report.
    print(f"\n{'='*60}")
    print(f"  {name}")
    print(f"{'='*60}")
    print(f"  Accuracy : {acc:.4f}")
    print(f"  ROC AUC  : {auc:.4f}")
    print(f"\n{report_str}")
    print(f"  Confusion matrix:")
    print(f"    TN={cm[0][0]:,}  FP={cm[0][1]:,}")
    print(f"    FN={cm[1][0]:,}  TP={cm[1][1]:,}")

    return {
        "accuracy": round(acc, 4),
        "roc_auc": round(auc, 4),
        "precision_0": round(report_dict["0"]["precision"], 4),
        "recall_0": round(report_dict["0"]["recall"], 4),
        "f1_0": round(report_dict["0"]["f1-score"], 4),
        "precision_1": round(report_dict["1"]["precision"], 4),
        "recall_1": round(report_dict["1"]["recall"], 4),
        "f1_1": round(report_dict["1"]["f1-score"], 4),
        "confusion_matrix": cm,
    }


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_pipeline() -> dict:
    """
    Execute the full training pipeline and return combined metrics.

    Returns
    -------
    dict with keys: class_balance, logistic_regression, xgboost,
    xgboost_best_params.
    """
    # -- 1. Load & preprocess ------------------------------------------------
    raw = load_data()
    processed = preprocess(raw, save=True)

    # -- 2. Separate features and target -------------------------------------
    X = processed.drop(columns=[TARGET])
    y = processed[TARGET]
    feature_names = X.columns.tolist()

    # Print class balance so we can verify the imbalance.
    balance = y.value_counts(normalize=True).to_dict()
    print("\n-- Class balance --------------------------------------------------")
    for label, pct in sorted(balance.items()):
        print(f"  Need_Maintenance = {label}: {pct:.2%}")

    # -- 3. Train/test split -------------------------------------------------
    # stratify=y ensures class proportions are preserved in both sets.
    # random_state=42 makes the split reproducible.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    print(f"\n  Train: {len(X_train):,} rows  |  Test: {len(X_test):,} rows")

    # -- 4. Scale features for LogReg ----------------------------------------
    # StandardScaler is fit ONLY on training data to prevent data leakage.
    # XGBoost does not need scaling (tree splits are scale-invariant).
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    # ========================================================================
    # MODEL 1: Logistic Regression Baseline
    # ========================================================================
    print("\n-- Training Logistic Regression baseline --------------------------")
    logreg = LogisticRegression(
        max_iter=1000,           # Generous iteration limit for convergence.
        random_state=RANDOM_STATE,
        solver="lbfgs",          # Default solver; efficient for this size.
        class_weight="balanced", # Up-weight the minority class (0).
    )
    logreg.fit(X_train_scaled, y_train)
    print("  [OK] LogReg trained")

    logreg_metrics = evaluate_model(
        "Logistic Regression (Baseline)",
        logreg, X_test, y_test,
        needs_scaling=True, scaler=scaler,
    )

    # ========================================================================
    # MODEL 2: Tuned XGBoost
    # ========================================================================
    print("\n-- Training XGBoost with RandomizedSearchCV -----------------------")

    # scale_pos_weight compensates for class imbalance in XGBoost.
    # It's the ratio of negative to positive examples.
    n_neg = (y_train == 0).sum()
    n_pos = (y_train == 1).sum()
    imbalance_ratio = n_neg / n_pos
    print(f"  scale_pos_weight = {imbalance_ratio:.3f}  (neg/pos ratio)")

    # Hyperparameter search space.
    # Broad enough to find a good model, narrow enough to finish quickly.
    param_distributions = {
        "max_depth": [3, 4, 5, 6, 7, 8],
        "learning_rate": [0.01, 0.05, 0.1, 0.2],
        "n_estimators": [100, 200, 300, 500],
        "scale_pos_weight": [imbalance_ratio, 1.0],
        "subsample": [0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
    }

    xgb_base = XGBClassifier(
        objective="binary:logistic",
        eval_metric="auc",
        random_state=RANDOM_STATE,
        tree_method="hist",  # Fast histogram-based training.
    )

    search = RandomizedSearchCV(
        estimator=xgb_base,
        param_distributions=param_distributions,
        n_iter=30,               # 30 random combinations.
        scoring="roc_auc",       # Optimise for AUC.
        cv=5,                    # 5-fold stratified cross-validation.
        random_state=RANDOM_STATE,
        n_jobs=-1,               # Use all CPU cores.
        verbose=1,
    )

    # Train XGBoost on raw (unscaled) features.
    search.fit(X_train, y_train)

    xgb_best = search.best_estimator_
    print(f"\n  [OK] Best params: {search.best_params_}")
    print(f"  [OK] Best CV AUC: {search.best_score_:.4f}")

    xgb_metrics = evaluate_model(
        "XGBoost (Tuned)",
        xgb_best, X_test, y_test,
    )

    # ========================================================================
    # Comparison table
    # ========================================================================
    print("\n" + "=" * 60)
    print("  MODEL COMPARISON")
    print("=" * 60)
    header = f"  {'Metric':<25s} {'LogReg':>10s} {'XGBoost':>10s} {'Delta':>10s}"
    print(header)
    print("  " + "-" * 55)

    comparison_rows = [
        ("Accuracy",      "accuracy"),
        ("ROC AUC",       "roc_auc"),
        ("Precision (0)", "precision_0"),
        ("Recall (0)",    "recall_0"),
        ("F1 (0)",        "f1_0"),
        ("Precision (1)", "precision_1"),
        ("Recall (1)",    "recall_1"),
        ("F1 (1)",        "f1_1"),
    ]

    for label, key in comparison_rows:
        lr_val = logreg_metrics[key]
        xg_val = xgb_metrics[key]
        delta = xg_val - lr_val
        sign = "+" if delta >= 0 else ""
        print(f"  {label:<25s} {lr_val:>10.4f} {xg_val:>10.4f} {sign}{delta:>9.4f}")

    # ========================================================================
    # Save artefacts
    # ========================================================================
    os.makedirs(MODELS_DIR, exist_ok=True)

    joblib.dump(logreg, LOGREG_PATH)
    joblib.dump(xgb_best, XGBOOST_PATH)
    joblib.dump(scaler, SCALER_PATH)

    # Save the ordered feature-name list so explain.py and app.py know
    # the exact column order the model expects.
    with open(FEATURE_NAMES_PATH, "w") as f:
        json.dump(feature_names, f)

    # Save combined metrics as JSON for programmatic access.
    all_metrics = {
        "class_balance": {str(k): round(v, 4) for k, v in balance.items()},
        "logistic_regression": logreg_metrics,
        "xgboost": xgb_metrics,
        "xgboost_best_params": {
            k: (float(v) if isinstance(v, (np.floating, float))
                else int(v) if isinstance(v, (np.integer, int))
                else v)
            for k, v in search.best_params_.items()
        },
    }
    with open(METRICS_PATH, "w") as f:
        json.dump(all_metrics, f, indent=2)

    print(f"\n  [OK] LogReg model   -> {LOGREG_PATH}")
    print(f"  [OK] XGBoost model  -> {XGBOOST_PATH}")
    print(f"  [OK] Scaler         -> {SCALER_PATH}")
    print(f"  [OK] Feature names  -> {FEATURE_NAMES_PATH}")
    print(f"  [OK] Metrics        -> {METRICS_PATH}")

    return all_metrics


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    run_pipeline()
