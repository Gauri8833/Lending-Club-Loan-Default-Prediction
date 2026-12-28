# Lending Club Loan Default Prediction — Final Project Report

**Date:** 2026-12-27  
**Project Status:** Finalized & Audited (Phases 1–5 Complete)  
**Final Audit Script:** [`scripts/phase5_final_audit.py`](../scripts/phase5_final_audit.py) (`ALL CHECKS PASSED`)  
**Final Metrics JSON:** [`metrics/phase5_final_metrics.json`](../metrics/phase5_final_metrics.json)  

---

## 1. Executive Summary

This project builds an end-to-end, leakage-free, and explainable machine learning pipeline to predict loan default (`not.fully.paid = 1`) on Lending Club borrower origination data (`loan_data (2).csv`, **9,578 loans**, **16.01% default rate**).

- **Critical Data Quality Discovery (Phase 2):** Row-by-row auditing uncovered that the accompanying `input.csv` and `output.csv` files suffered from an off-by-one column-slicing defect (`input.csv` col 12 leaked `not.fully.paid`, while `output.csv` col 0 encoded `purpose == 'small_business'`). Both files were excluded permanently, and `loan_data (2).csv` was used as the sole source of truth.
- **Model Selection (Phases 3–4):** Using strict **5-Fold Stratified Cross-Validation** on the 80% training split (`7,662` rows, `random_state=42`), **Phase 4 Tuned `LogisticRegression`** (`class_weight='balanced'`, `C=5.0`, `solver='liblinear'`, 28 engineered + encoded features) achieved the highest **CV ROC-AUC (`0.6799`)** and **CV PR-AUC (`0.2926`)**, outperforming Phase 3 Baseline `LogisticRegression` (`0.6770`), Tuned `XGBoost` (`0.6754`), and Tuned `RandomForest` (`0.6736`).
- **Final Holdout Performance (`1,916` rows, `307` defaults):**
  - `ROC-AUC = 0.6794`, `PR-AUC = 0.2873` (vs `0.1602` random baseline)
  - At `th = 0.50`: `Precision = 0.2447`, `Recall = 0.5993`, `F1 = 0.3475`, `CM = [[1041, 568], [123, 184]]`
  - At `th = 0.55` (OOF F1-tuned): `Precision = 0.2564`, `Recall = 0.4560`, `F1 = 0.3283`, `CM = [[1203, 406], [167, 140]]`

---

## 2. Dataset & Leakage Audit Summary (Phases 1–2)

- **Main Dataset:** `C:\Lending-Club-Loan-Default-Prediction\Lending_Dataset\loan_data (2).csv`
  - **Shape:** `9,578` rows × `14` columns (`13` origination predictors + `not.fully.paid`)
  - **Missing Values:** `0` (`0.0000%`) | **Duplicate Rows:** `0`
  - **Target Distribution:** `8,045` Fully Paid (`83.99%`) vs. `1,533` Not Fully Paid (`16.01%`), ~5.25 : 1 imbalance.
- **Excluded Files:** `input.csv` and `output.csv` are excluded from all code in `src/`, `scripts/`, and `phase5_xai/`.

---

## 3. Methodology & Model Comparison (Phases 3–4)

1. **Leakage-Free Splitting & Preprocessing (`src/preprocessing.py`, `src/features.py`):**
   - Stratified 80:20 split (`7,662` train / `1,916` test, `random_state=42`) performed **before** any imputation, encoding, or scaling.
   - `LendingFeatureEngineer` adds 9 deterministic origination-time features (`annual_inc`, `installment_to_income`, `revol_bal_to_income`, `log_revol_bal`, `log_inq_last_6mths`, `credit_line_years`, `inq_per_year_cr`, `fico_x_int_rate`, `has_derogatory`).
   - `ColumnTransformer` applies `SimpleImputer(median)` + `StandardScaler` on numericals and `SimpleImputer(most_frequent)` + `OneHotEncoder(handle_unknown='ignore')` on `purpose`.
2. **Cross-Validation & Tuning Results (`X_train` Only):**

| Model | CV ROC-AUC | CV PR-AUC | Holdout ROC-AUC | Holdout PR-AUC | Holdout F1 (`th=0.50`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Phase 4 Tuned LogisticRegression** *(Selected)* | **0.6799** | **0.2926** | 0.6794 | 0.2873 | **0.3475** |
| **Phase 3 Baseline LogisticRegression** | 0.6770 | 0.2908 | **0.6844** | **0.3029** | 0.3385 |
| **Phase 4 Tuned XGBoost** | 0.6754 | 0.2919 | 0.6643 | 0.2809 | 0.3454 |
| **Phase 4 Tuned RandomForest** | 0.6736 | 0.2922 | 0.6604 | 0.2700 | 0.2481 |

*(Note: `lightgbm` was not installed in the environment.)*

---

## 4. Explainable AI Findings (Phase 5 SHAP Analysis)

Using `shap.LinearExplainer` (`shap 0.51.0`) on `X_test` with `X_train` as background (`phase5_xai/phase5_shap_analysis.py`):
- **Top Global Default Drivers (Mean $|\text{SHAP}|$):** `int.rate` (`1.7433`), `fico_x_int_rate` (`1.5268`), `fico` (`0.7009`), `log.annual.inc` (`0.1582`), `purpose_credit_card` (`0.1098`), `inq.last.6mths` (`0.1089`), `credit.policy` (`0.1054`), `purpose_debt_consolidation` (`0.1020`), `installment_to_income` (`0.1017`), and `has_derogatory` (`0.1010`).
- **Individual Borrower Insights:**
  - **High-Risk (`Test Row #1562`, Prob = `89.09%`, Actual = Default):** Driven by low FICO (`667`), `15` recent credit inquiries, high `installment_to_income`, and `credit.policy = 0`.
  - **Low-Risk (`Test Row #1810`, Prob = `6.68%`, Actual = Fully Paid):** Driven by prime FICO (`812`), low interest rate (`7.43%`), `1.0%` revolving utilization, `0` recent inquiries, and `credit_card` purpose.

---

## 5. Final Verification, Reproducibility & Visualizations

- **Fit Isolation:** `StandardScaler.mean_` in `models/final_model_pipeline.joblib` matches `X_train` engineered means to `1e-10` and differs from full-dataset means.
- **Reproducibility:** Fresh pipeline re-fit with `random_state=42` reproduces identical `X_test` probabilities (`max diff <= 1e-12`).
- **Calibration Note:** Because `class_weight='balanced'` shifts predicted probabilities upward (`Brier = 0.2233` on holdout, see `reports/figures/phase5_final_evaluation_summary.png`), predicted scores are best used for **risk ranking** or thresholded decisioning (`th=0.50` for higher recall `59.93%`; `th=0.55` for higher precision `25.64%`), or paired with Platt/isotonic calibration if calibrated dollar expected-loss estimates are needed.
- **Saved Final Artifacts:**
  - `models/final_model_pipeline.joblib` & `models/final_preprocessor.joblib`
  - `metrics/phase5_final_metrics.json`
  - `reports/figures/phase5_final_evaluation_summary.png` (plus 5 Phase 4 plots in `reports/figures/` and 8 SHAP plots in `phase5_xai/figures/`)
