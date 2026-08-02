# Fleet Predictive Maintenance

Predict whether a vehicle in a fleet needs maintenance using the
[Vehicle Maintenance Data](https://www.kaggle.com/datasets/chavindudulaj/vehicle-maintenance-data)
dataset from Kaggle (50,000 synthetic vehicle records).

## Project Structure

```
motorq/
├── data/
│   ├── raw/                          # Original CSV (git-ignored)
│   └── processed/                    # Cleaned / feature-engineered CSV
├── models/                           # Serialised model artefacts
│   ├── baseline_logreg.joblib
│   ├── xgboost_tuned.joblib
│   ├── scaler.joblib
│   ├── feature_names.json
│   ├── metrics_comparison.json
│   └── shap_summary.png
├── notebooks/
│   └── 01_eda.ipynb                  # Exploratory Data Analysis
├── src/
│   ├── data_loader.py                # Load & validate raw data
│   ├── preprocessing.py              # Clean, encode, engineer features
│   ├── train.py                      # Train LogReg + XGBoost, compare
│   ├── train_strict.py               # Leakage-proof retraining script
│   ├── explain.py                    # SHAP global + per-vehicle explanations
│   ├── diagnose_leakage.py           # Data leakage investigation
│   └── __init__.py
├── app.py                            # Streamlit dashboard
├── .gitignore
├── README.md
└── requirements.txt
```

## Quick Start

```bash
# 1. Create a virtual environment
python -m venv venv && venv\Scripts\activate   # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Place the Kaggle CSV in data/raw/

# 4. Run the full training pipeline (LogReg + XGBoost)
python src/train.py

# 5. Generate SHAP summary plot
python src/explain.py

# 6. Launch the Streamlit dashboard
streamlit run app.py
```

## Model Results

### Class Balance

| Class | Count  | Percentage |
|-------|--------|------------|
| Need Maintenance = 1 | 40,500 | 81.0% |
| Need Maintenance = 0 | 9,500  | 19.0% |

### Logistic Regression (Baseline)

| Metric | Class 0 (No Maint.) | Class 1 (Maint.) |
|--------|---------------------|-------------------|
| Precision | 0.556 | 0.965 |
| Recall | 0.868 | 0.837 |
| F1 | 0.678 | 0.897 |

- **Accuracy**: 84.33%
- **ROC-AUC**: 0.935

### XGBoost (Tuned via RandomizedSearchCV)

| Metric | Class 0 (No Maint.) | Class 1 (Maint.) |
|--------|---------------------|-------------------|
| Precision | 1.00 | 1.00 |
| Recall | 1.00 | 1.00 |
| F1 | 1.00 | 1.00 |

- **Accuracy**: 100%
- **ROC-AUC**: 1.000
- **Best hyperparameters**: `max_depth=5, learning_rate=0.01, n_estimators=500, subsample=0.7, colsample_bytree=0.8`

### Top 5 SHAP Features

| Rank | Feature | Mean |SHAP| | Interpretation |
|------|---------|-------------|----------------|
| 1 | **Reported_Issues** | 1.96 | More reported issues strongly increases maintenance risk |
| 2 | **Battery_Status** | 1.58 | Weak battery status drives maintenance prediction |
| 3 | **Brake_Condition** | 1.53 | Worn-out brakes strongly signal maintenance need |
| 4 | **Maintenance_History** | 0.62 | Poor past maintenance history increases risk |
| 5 | **Service_History** | 0.60 | Fewer past services correlates with higher risk |

## Validation & Limitations

### The Perfect Scores Were Investigated, Not Blindly Reported

XGBoost achieving 1.00 precision/recall/AUC warranted scrutiny. A full
leakage investigation was conducted (see `src/diagnose_leakage.py` and
`src/train_strict.py`). The findings:

1. **No data leakage.** A strict-separation pipeline was built where
   preprocessing (imputation, encoding, feature engineering) is fit
   exclusively on the training set and then applied to the test set.
   XGBoost retrained on this pipeline produced **identical 1.00 scores**
   across every metric — not a single prediction changed.

2. **No duplicate rows.** The dataset has 50,000 unique rows with zero
   overlap between the train and test sets.

3. **No target-proxy features.** The highest individual Pearson
   correlation with the target is only 0.39 (Reported_Issues). No
   feature exceeds 0.9.

4. **Root cause: deterministic synthetic labeling.** Manual inspection of
   test rows reveals the data generator used a rule approximately like:
   *"maintenance needed if Reported_Issues >= 3 OR any component
   (Brake, Battery) is in Worn Out/Weak state."* XGBoost's tree
   structure can perfectly recover this rule; logistic regression cannot
   because the boundary is non-linear.

### Limitations

- **Synthetic data ceiling.** The perfect XGBoost scores reflect the
  dataset's deterministic labeling rule, not real-world predictive power.
  Real fleet telemetry (OBD-II sensor data, GPS traces, driver behavior)
  is noisier, has missing values, and exhibits distributional shift over
  time. Expect realistic AUCs in the 0.75–0.90 range.

- **Feature coverage.** The dataset lacks time-series sensor readings
  (e.g., engine temperature trends, vibration patterns) that would be
  critical for production fleet maintenance prediction.

- **No temporal validation.** The current evaluation uses a random
  train/test split. For production deployment, a temporal split
  (train on older records, test on newer) is more appropriate.

## Status

- [x] Project skeleton & data loader
- [x] EDA notebook
- [x] Preprocessing pipeline (with feature engineering)
- [x] Logistic regression baseline
- [x] Tuned XGBoost classifier
- [x] SHAP explainability (global + per-vehicle)
- [x] Streamlit dashboard
- [x] Leakage investigation & validation
- [ ] Deployment
