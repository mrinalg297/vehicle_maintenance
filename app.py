"""
app.py -- Streamlit dashboard for Fleet Predictive Maintenance.

This is a single-page web app that lets a fleet operator:

    1. Enter vehicle details via a form (vehicle model, mileage,
       brake condition, etc.).
    2. Get a maintenance-risk prediction (probability + label).
    3. See a SHAP-based explanation of WHY the model made that
       prediction (top 5 contributing features with direction).
    4. View a SHAP waterfall plot for visual explanation.

The sidebar shows model performance metrics and the global SHAP
feature-importance plot.

Usage
-----
    streamlit run app.py

Design notes
------------
- The XGBoost model and SHAP explainer are loaded once at startup via
  @st.cache_resource, so subsequent predictions are fast.
- The input form mirrors the raw dataset columns.  User inputs are
  preprocessed (ordinal encoding + one-hot encoding) to match the
  exact feature format the model was trained on.
- SHAP explanation is computed on-the-fly for each prediction.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import streamlit as st
import shap
import matplotlib
matplotlib.use("Agg")  # Must be set before pyplot import.
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------

PROJECT_ROOT = os.path.join(os.path.dirname(__file__))
sys.path.insert(0, PROJECT_ROOT)

from src.explain import load_model_and_features, get_explainer

MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
METRICS_PATH = os.path.join(MODELS_DIR, "metrics_comparison.json")
SHAP_PLOT_PATH = os.path.join(MODELS_DIR, "shap_summary.png")


# ---------------------------------------------------------------------------
# Cached model loading -- runs once at startup, stays in memory.
# ---------------------------------------------------------------------------

@st.cache_resource
def load_artefacts():
    """Load the XGBoost model, feature names, and SHAP explainer."""
    model, feature_names = load_model_and_features()
    explainer = get_explainer(model)
    return model, feature_names, explainer


# ---------------------------------------------------------------------------
# Encoding maps and category lists
# ---------------------------------------------------------------------------

# Ordinal maps -- must match preprocessing.py exactly.
ORDINAL_MAPS = {
    "Maintenance_History": {"Poor": 0, "Average": 1, "Good": 2},
    "Tire_Condition":      {"Worn Out": 0, "Good": 1, "New": 2},
    "Brake_Condition":     {"Worn Out": 0, "Good": 1, "New": 2},
    "Battery_Status":      {"Weak": 0, "Good": 1, "New": 2},
}

# Nominal category lists -- must match the training data.
# One-hot encoding uses drop_first=True, so the first item in each list
# is the dropped (reference) category.
VEHICLE_MODELS = ["Bus", "Car", "Motorcycle", "Sedan", "SUV", "Truck", "Van"]
FUEL_TYPES = ["Diesel", "Electric", "Hybrid", "Petrol"]
TRANSMISSION_TYPES = ["Automatic", "Manual"]
OWNER_TYPES = ["First", "Second", "Third"]


# ---------------------------------------------------------------------------
# Input preprocessing
# ---------------------------------------------------------------------------

def build_feature_row(user_input: dict, feature_names: list) -> pd.DataFrame:
    """
    Convert raw user inputs into a single-row DataFrame matching the
    trained model's expected feature order.

    Steps:
    1. Pass through numeric features unchanged.
    2. Compute engineered features (Mileage_Per_Year, Days_Since_Service).
    3. Ordinal-encode ordered categoricals to integers.
    4. One-hot-encode nominal categoricals (drop_first=True).
    5. Align columns to match training feature order.

    Parameters
    ----------
    user_input    : dict of raw form values (strings and numbers).
    feature_names : list of str, the ordered column names from training.

    Returns
    -------
    pd.DataFrame with 1 row and columns matching feature_names.
    """
    row = {}

    # -- Numeric features (pass through as-is) -------------------------------
    row["Mileage"] = user_input["Mileage"]
    row["Reported_Issues"] = user_input["Reported_Issues"]
    row["Vehicle_Age"] = user_input["Vehicle_Age"]
    row["Engine_Size"] = user_input["Engine_Size"]
    row["Odometer_Reading"] = user_input["Odometer_Reading"]
    row["Insurance_Premium"] = user_input["Insurance_Premium"]
    row["Service_History"] = user_input["Service_History"]
    row["Accident_History"] = user_input["Accident_History"]
    row["Fuel_Efficiency"] = user_input["Fuel_Efficiency"]

    # -- Engineered features -------------------------------------------------
    safe_age = max(user_input["Vehicle_Age"], 1)  # Avoid division by zero.
    row["Mileage_Per_Year"] = user_input["Mileage"] / safe_age
    row["Days_Since_Service"] = user_input["Days_Since_Service"]

    # -- Ordinal encoding (ordered categoricals -> integers) -----------------
    row["Maintenance_History"] = ORDINAL_MAPS["Maintenance_History"][user_input["Maintenance_History"]]
    row["Tire_Condition"] = ORDINAL_MAPS["Tire_Condition"][user_input["Tire_Condition"]]
    row["Brake_Condition"] = ORDINAL_MAPS["Brake_Condition"][user_input["Brake_Condition"]]
    row["Battery_Status"] = ORDINAL_MAPS["Battery_Status"][user_input["Battery_Status"]]

    # -- One-hot encoding (nominal categoricals -> binary columns) -----------
    # For each nominal category, create binary columns for all values
    # EXCEPT the first (drop_first=True to match training).

    for vm in VEHICLE_MODELS[1:]:  # Drop "Bus" (reference category)
        row[f"Vehicle_Model_{vm}"] = 1 if user_input["Vehicle_Model"] == vm else 0

    for ft in FUEL_TYPES[1:]:  # Drop "Diesel"
        row[f"Fuel_Type_{ft}"] = 1 if user_input["Fuel_Type"] == ft else 0

    for tt in TRANSMISSION_TYPES[1:]:  # Drop "Automatic"
        row[f"Transmission_Type_{tt}"] = 1 if user_input["Transmission_Type"] == tt else 0

    for ot in OWNER_TYPES[1:]:  # Drop "First"
        row[f"Owner_Type_{ot}"] = 1 if user_input["Owner_Type"] == ot else 0

    # -- Align to training column order --------------------------------------
    df = pd.DataFrame([row])
    for col in feature_names:
        if col not in df.columns:
            df[col] = 0  # Add missing columns as 0.
    df = df[feature_names]  # Reorder to match training.

    return df


# ===========================================================================
# Streamlit app
# ===========================================================================

def main():
    # -- Page config ---------------------------------------------------------
    st.set_page_config(
        page_title="Fleet Predictive Maintenance",
        page_icon="wrench",
        layout="wide",
    )

    # -- Header --------------------------------------------------------------
    st.title("Fleet Predictive Maintenance")
    st.markdown(
        "Enter vehicle details below to predict whether maintenance is needed, "
        "and see which factors drive the prediction."
    )

    # Load model artefacts (cached -- only runs once).
    model, feature_names, explainer = load_artefacts()

    # -- Sidebar: model performance ------------------------------------------
    with st.sidebar:
        st.header("Model Performance")
        if os.path.exists(METRICS_PATH):
            with open(METRICS_PATH) as f:
                metrics = json.load(f)

            col1, col2 = st.columns(2)
            with col1:
                st.metric("LogReg AUC", metrics["logistic_regression"]["roc_auc"])
            with col2:
                st.metric("XGBoost AUC", metrics["xgboost"]["roc_auc"])

            st.markdown("---")
            st.subheader("Class Balance")
            balance = metrics.get("class_balance", {})
            for label, pct in balance.items():
                st.write(f"Need_Maintenance = {label}: **{pct:.2%}**")

        st.markdown("---")
        st.subheader("Global Feature Importance")
        if os.path.exists(SHAP_PLOT_PATH):
            st.image(SHAP_PLOT_PATH, width="stretch")
        else:
            st.info("Run `python src/explain.py` to generate the SHAP summary plot.")

    # -- Input form ----------------------------------------------------------
    st.header("Vehicle Details")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Vehicle Info")
        vehicle_model = st.selectbox("Vehicle Model", VEHICLE_MODELS)
        vehicle_age = st.number_input("Vehicle Age (years)", min_value=0, max_value=30, value=5)
        mileage = st.number_input("Mileage (km)", min_value=0, max_value=500000, value=50000)
        engine_size = st.selectbox("Engine Size (cc)", [1000, 1500, 2000, 2500, 3000, 3500])
        odometer_reading = st.number_input("Odometer Reading", min_value=0, max_value=500000, value=50000)

    with col2:
        st.subheader("Service & History")
        fuel_type = st.selectbox("Fuel Type", FUEL_TYPES)
        transmission = st.selectbox("Transmission", TRANSMISSION_TYPES)
        owner_type = st.selectbox("Owner Type", OWNER_TYPES)
        maintenance_history = st.selectbox("Maintenance History", ["Poor", "Average", "Good"])
        service_history = st.number_input("Service History (# of services)", min_value=0, max_value=20, value=5)
        accident_history = st.number_input("Accident History (# of accidents)", min_value=0, max_value=10, value=0)

    with col3:
        st.subheader("Current Condition")
        reported_issues = st.number_input("Reported Issues", min_value=0, max_value=10, value=0)
        tire_condition = st.selectbox("Tire Condition", ["New", "Good", "Worn Out"])
        brake_condition = st.selectbox("Brake Condition", ["New", "Good", "Worn Out"])
        battery_status = st.selectbox("Battery Status", ["New", "Good", "Weak"])
        insurance_premium = st.number_input("Insurance Premium", min_value=0, max_value=50000, value=15000)
        fuel_efficiency = st.number_input("Fuel Efficiency (km/l)", min_value=5.0, max_value=30.0, value=15.0, step=0.5)
        days_since_service = st.number_input("Days Since Last Service", min_value=0, max_value=730, value=90)

    # -- Predict button ------------------------------------------------------
    st.markdown("---")
    if st.button("Predict Maintenance Risk", type="primary", use_container_width=True):

        # Gather all form inputs into a dict.
        user_input = {
            "Vehicle_Model": vehicle_model,
            "Mileage": mileage,
            "Maintenance_History": maintenance_history,
            "Reported_Issues": reported_issues,
            "Vehicle_Age": vehicle_age,
            "Fuel_Type": fuel_type,
            "Transmission_Type": transmission,
            "Engine_Size": engine_size,
            "Odometer_Reading": odometer_reading,
            "Days_Since_Service": days_since_service,
            "Owner_Type": owner_type,
            "Insurance_Premium": insurance_premium,
            "Service_History": service_history,
            "Accident_History": accident_history,
            "Fuel_Efficiency": fuel_efficiency,
            "Tire_Condition": tire_condition,
            "Brake_Condition": brake_condition,
            "Battery_Status": battery_status,
        }

        # Preprocess the input to match the model's expected format.
        feature_row = build_feature_row(user_input, feature_names)

        # Get prediction probability.
        prob = model.predict_proba(feature_row)[0][1]
        prediction = "MAINTENANCE NEEDED" if prob >= 0.5 else "NO MAINTENANCE NEEDED"

        # -- Display prediction results --------------------------------------
        st.markdown("---")
        res_col1, res_col2 = st.columns([1, 2])

        with res_col1:
            if prob >= 0.5:
                st.error(f"### {prediction}")
            else:
                st.success(f"### {prediction}")
            st.metric("Risk Probability", f"{prob:.1%}")

        # -- SHAP explanation for this specific vehicle ----------------------
        with res_col2:
            st.subheader("Why this prediction?")

            # Compute SHAP values for the single input row.
            shap_values = explainer.shap_values(feature_row)
            sv = shap_values[0]

            # Build and sort the explanation table by |SHAP value|.
            explanations = []
            for i, feat in enumerate(feature_names):
                explanations.append({
                    "Feature": feat,
                    "Value": feature_row.iloc[0][feat],
                    "SHAP Value": round(float(sv[i]), 4),
                    "Direction": "Increases risk" if sv[i] > 0 else "Decreases risk",
                })
            explanations.sort(key=lambda x: abs(x["SHAP Value"]), reverse=True)

            # Show top 5 contributing features.
            for exp in explanations[:5]:
                icon = "red_circle" if exp["Direction"] == "Increases risk" else "green_circle"
                st.write(
                    f":{icon}: **{exp['Feature']}** = {exp['Value']} "
                    f"(SHAP: {exp['SHAP Value']:+.4f} -- {exp['Direction']})"
                )

            # Show a SHAP waterfall plot for this vehicle.
            st.subheader("SHAP Waterfall Plot")
            explanation_obj = shap.Explanation(
                values=sv,
                base_values=explainer.expected_value,
                data=feature_row.iloc[0].values,
                feature_names=feature_names,
            )
            fig, ax = plt.subplots(figsize=(8, 5))
            shap.plots.waterfall(explanation_obj, max_display=10, show=False)
            st.pyplot(fig)
            plt.close()


if __name__ == "__main__":
    main()
