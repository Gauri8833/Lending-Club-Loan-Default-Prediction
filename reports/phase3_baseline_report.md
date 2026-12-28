# Phase 3: Data Preprocessing & Baseline Model Report

**Date:** 2026-12-26  
**Source Dataset:** `C:\Lending-Club-Loan-Default-Prediction\Lending_Dataset\loan_data (2).csv` (9,578 rows × 14 columns)  
**Target Variable:** `not.fully.paid` (`0` = Fully Paid, `1` = Not Fully Paid / Default)  
**Random State:** `42`

---

## 1. Pipeline Architecture & Leakage Prevention

- **Single Source of Truth:** Only `loan_data (2).csv` was used; `input.csv` and `output.csv` were excluded per Phase 2 findings.
- **Target Isolation:** `not.fully.paid` was separated into `y` and explicitly removed from `X` (13 features).
- **Stratified Split Before Preprocessing:** An 80:20 stratified train/test split (`random_state=42`) was performed **prior** to fitting any imputer, scaler, or encoder:
  - **Training set:** 7,662 rows × 13 features (`1,226` defaults, `16.00%`)
  - **Holdout test set:** 1,916 rows × 13 features (`307` defaults, `16.02%`)
- **Preprocessing (`ColumnTransformer` in `src/preprocessing.py`):**
  - **Numerical features (12):** `SimpleImputer(strategy="median")` → `StandardScaler()`
  - **Categorical feature (`purpose`, 7 categories):** `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`
  - Output feature count after transformation: **19** features.
- **Artifacts Saved:**
  - `models/preprocessor.joblib`
  - `models/baseline_logreg_pipeline.joblib`
  - `metrics/phase3_baseline_metrics.json`

---

## 2. Baseline Model Configuration

- **Estimator:** `LogisticRegression(class_weight="balanced", random_state=42, max_iter=1000)`
- **Class Imbalance Handling:** `class_weight="balanced"` (automatically weights Class 1 inversely proportional to its frequency, ~5.25× Class 0).

---

## 3. Evaluation Results

### A. Training Set — 5-Fold Stratified Cross-Validation (No Test Data Used)

| Metric | Mean | Std Dev |
| :--- | :---: | :---: |
| **ROC-AUC** | 0.6770 | ± 0.0058 |
| **PR-AUC (Average Precision)** | 0.2908 | ± 0.0179 |
| **Precision (Class 1)** | 0.2440 | ± 0.0046 |
| **Recall (Class 1)** | 0.5970 | ± 0.0214 |
| **F1-Score (Class 1)** | 0.3464 | ± 0.0067 |

### B. Holdout Test Set (1,916 rows)

**Confusion Matrix** (rows = actual `[0, 1]`, columns = predicted `[0, 1]`):

| | Predicted 0 (Paid) | Predicted 1 (Default) |
| :--- | :---: | :---: |
| **Actual 0 (Paid)** | **1,052** (TN) | **557** (FP) |
| **Actual 1 (Default)** | **131** (FN) | **176** (TP) |

**Key Metrics:**

| Metric | Value |
| :--- | :---: |
| **ROC-AUC** | **0.6844** |
| **PR-AUC (Average Precision)** | **0.3029** *(random baseline = 0.1602)* |
| **Precision (Class 1)** | **0.2401** |
| **Recall (Class 1)** | **0.5733** |
| **F1-Score (Class 1)** | **0.3385** |
| **Accuracy** | 0.6409 |

---

## 4. Interpretation & Next Steps

- The Logistic Regression baseline establishes a clean, leakage-free benchmark (`ROC-AUC = 0.6844`, `PR-AUC = 0.3029`, `Recall = 57.33%` on defaults).
- Because `revol.bal`, `days.with.cr.line`, `inq.last.6mths`, and `delinq.2yrs` are strongly right-skewed and non-linear relationships likely exist (e.g., interactions between `fico`, `int.rate`, and `dti`), tree-based ensembles (Random Forest, XGBoost, LightGBM) and log-transform/feature engineering are expected to improve discrimination in Phase 4.
