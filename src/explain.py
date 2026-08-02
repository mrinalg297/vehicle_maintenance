"""
explain.py -- SHAP-based model explainability for the XGBoost classifier.

This module provides two levels of explanation:

1. **Global**: Which features matter most across the entire dataset?
   -> generate_summary_plot() creates a SHAP beeswarm plot saved as PNG.

2. **Per-vehicle**: Why did this specific vehicle get its prediction?
   -> explain_single_vehicle() returns the top N features driving the
      prediction, with SHAP values and direction (increases/decreases risk).

We use shap.TreeExplainer because it computes EXACT Shapley values for
tree-based models (XGBoost, LightGBM, Random Forest) without sampling
approximation.  It is also much faster than the model-agnostic
KernelExplainer.

Usage
-----
    # Standalone: generate and save the global SHAP summary plot.
    python src/explain.py

    # Programmatic: explain a single vehicle.
    from src.explain import explain_single_vehicle
    explanations = explain_single_vehicle(X_test.iloc[[0]], top_n=3)
    for e in explanations:
        print(f"{e['feature']}: {e['shap_value']:+.4f} ({e['direction']})")
"""

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend (safe for servers/CI).
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------

PROJECT_ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJECT_ROOT)

MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
XGBOOST_PATH = os.path.join(MODELS_DIR, "xgboost_tuned.joblib")
FEATURE_NAMES_PATH = os.path.join(MODELS_DIR, "feature_names.json")
SUMMARY_PLOT_PATH = os.path.join(MODELS_DIR, "shap_summary.png")


# ---------------------------------------------------------------------------
# Model and explainer loading
# ---------------------------------------------------------------------------

def load_model_and_features():
    """
    Load the trained XGBoost model and the ordered feature-name list.

    Returns
    -------
    tuple of (model, feature_names)
        model         : fitted XGBClassifier
        feature_names : list of str, in the column order the model expects
    """
    model = joblib.load(XGBOOST_PATH)
    with open(FEATURE_NAMES_PATH, "r") as f:
        feature_names = json.load(f)
    return model, feature_names


def get_explainer(model):
    """
    Create a SHAP TreeExplainer for the given tree-based model.

    TreeExplainer computes exact Shapley values by exploiting the tree
    structure.  It is the recommended explainer for XGBoost, LightGBM,
    and Random Forest models.
    """
    return shap.TreeExplainer(model)


# ---------------------------------------------------------------------------
# Global explanation: summary plot
# ---------------------------------------------------------------------------

def generate_summary_plot(X_sample: pd.DataFrame = None, save_path: str = SUMMARY_PLOT_PATH):
    """
    Generate and save a SHAP beeswarm summary plot.

    The beeswarm plot shows, for each feature:
    - How much impact it has on predictions (x-axis = SHAP value).
    - How high/low feature values relate to positive/negative SHAP
      values (colour gradient).

    Parameters
    ----------
    X_sample : pd.DataFrame, optional
        Feature matrix to compute SHAP values for.  If None, loads the
        full dataset and samples 1000 rows (for speed).
    save_path : str
        File path where the PNG will be saved.

    Returns
    -------
    np.ndarray
        SHAP values matrix (n_samples x n_features).
    """
    model, feature_names = load_model_and_features()
    explainer = get_explainer(model)

    # Load a sample if none provided.
    if X_sample is None:
        from src.data_loader import load_data
        from src.preprocessing import preprocess
        raw = load_data()
        processed = preprocess(raw, save=False)
        X = processed.drop(columns=["Need_Maintenance"])
        # Sample 1000 rows for speed -- beeswarm with 50k points is slow.
        X_sample = X.sample(n=min(1000, len(X)), random_state=42)

    shap_values = explainer.shap_values(X_sample)

    # Create and save the beeswarm summary plot.
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_sample, show=False, max_display=15)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [OK] SHAP summary plot saved to {save_path}")

    # Print top features ranked by mean absolute SHAP value.
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    importance = pd.Series(mean_abs_shap, index=X_sample.columns)
    importance = importance.sort_values(ascending=False)

    print("\n-- Top 10 features by mean |SHAP value| --------------------------")
    for feat, val in importance.head(10).items():
        print(f"  {feat:30s}  {val:.4f}")

    return shap_values


# ---------------------------------------------------------------------------
# Per-vehicle explanation
# ---------------------------------------------------------------------------

def explain_single_vehicle(
    feature_row: pd.DataFrame,
    top_n: int = 3,
) -> list[dict]:
    """
    Explain a single vehicle's maintenance-risk prediction.

    Takes a 1-row DataFrame of feature values and returns the top N
    features driving the prediction, ranked by absolute SHAP value.

    Parameters
    ----------
    feature_row : pd.DataFrame
        A single-row DataFrame with the same columns as the training
        data (in any order -- columns are reordered internally).
    top_n : int, default 3
        Number of top contributing features to return.

    Returns
    -------
    list of dict, each with keys:
        - feature    : str, feature name
        - shap_value : float, raw SHAP value (positive = increases risk)
        - direction  : str, "increases risk" or "decreases risk"
        - value      : the feature's actual value for this vehicle

    Example
    -------
    >>> results = explain_single_vehicle(X_test.iloc[[42]], top_n=3)
    >>> for r in results:
    ...     print(f"{r['feature']}: {r['shap_value']:+.4f} ({r['direction']})")
    Reported_Issues: +1.2340 (increases risk)
    Battery_Status: -0.8721 (decreases risk)
    Brake_Condition: +0.5123 (increases risk)
    """
    model, feature_names = load_model_and_features()
    explainer = get_explainer(model)

    # Reorder columns to match the training column order.
    feature_row = feature_row[feature_names]

    # Compute SHAP values (returns 2-D array: 1 row x n_features).
    shap_values = explainer.shap_values(feature_row)
    sv = shap_values[0]

    # Build a list of (feature, shap_value, direction, value) dicts.
    contributions = []
    for i, feat in enumerate(feature_names):
        contributions.append({
            "feature": feat,
            "shap_value": round(float(sv[i]), 4),
            "direction": "increases risk" if sv[i] > 0 else "decreases risk",
            "value": feature_row.iloc[0][feat],
        })

    # Sort by absolute SHAP value (most impactful first) and return top N.
    contributions.sort(key=lambda x: abs(x["shap_value"]), reverse=True)
    return contributions[:top_n]


# ---------------------------------------------------------------------------
# Standalone entry point: generate the global summary plot.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("Generating SHAP summary plot...")
    generate_summary_plot()
    print("\nDone.")
