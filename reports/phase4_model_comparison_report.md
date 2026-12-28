# Phase 4: Model Comparison, Feature Engineering & Hyperparameter Tuning Report

**Date:** 2026-12-26  
**Source Dataset:** `C:\Lending-Club-Loan-Default-Prediction\Lending_Dataset\loan_data (2).csv` (9,578 rows × 14 columns)  
**Split:** Same 80:20 Stratified Split as Phase 3 (`7,662` train / `1,916` test, `random_state=42`)  
**Phase 1–3 Preservation:** All Phase 1–3 scripts, models, metrics, and reports were preserved untouched.  
**Environment Note:** `scikit-learn 1.8.0` and `xgboost 3.2.0` are installed; `lightgbm` is not installed in this environment.

---

## 1. Feature Engineering (`src/features.py`)

Added 9 deterministic, origination-time domain features via `LendingFeatureEngineer` inside the `sklearn` `Pipeline` (zero cross-row or target leakage):

- `annual_inc` = $\exp(\text{log.annual.inc})$
- `installment_to_income` = $\text{installment} / (\text{annual\_inc}/12 + 10^{-6})$
- `revol_bal_to_income` = $\text{revol.bal} / (\text{annual\_inc} + 10^{-6})$
- `log_revol_bal` = $\ln(1 + \text{revol.bal})$
- `log_inq_last_6mths` = $\ln(1 + \text{inq.last.6mths})$
- `credit_line_years` = $\text{days.with.cr.line} / 365.25$
- `inq_per_year_cr` = $\text{inq.last.6mths} / (\text{credit\_line\_years} + 0.5)$
- `fico_x_int_rate` = $\text{fico} \times \text{int.rate}$
- `has_derogatory` = `1` if `delinq.2yrs > 0` or `pub.rec > 0` else `0`

### Stage 1: 5-Fold Stratified CV Comparison (Raw vs. Engineered Features on `X_train`)

| Model | Feature Set | CV ROC-AUC | CV PR-AUC | CV F1 (Class 1) |
| :--- | :--- | :---: | :---: | :---: |
| **LogisticRegression** | Raw (19 cols) | 0.6770 | 0.2908 | 0.3464 |
| **LogisticRegression** | **Engineered (28 cols)** | **0.6798** | **0.2935** | **0.3485** |
| **RandomForest** | Raw (19 cols) | 0.6493 | 0.2647 | 0.0193 |
| **RandomForest** | **Engineered (28 cols)** | **0.6586** | **0.2746** | 0.0192 |
| **XGBoost** | Raw (19 cols) | 0.6533 | 0.2719 | 0.3277 |
| **XGBoost** | **Engineered (28 cols)** | **0.6635** | **0.2820** | **0.3410** |

Feature engineering improved 5-fold CV ROC-AUC and PR-AUC across **all three** model families.

---

## 2. Hyperparameter Tuning (5-Fold Stratified `RandomizedSearchCV` on `X_train`)

All tuning was performed strictly on `X_train` (`7,662` rows) with `refit="roc_auc"` and class imbalance weighting (`class_weight="balanced"` for LR/RF; `scale_pos_weight=5.2496` for XGBoost):

| Model | Best CV ROC-AUC | Best CV PR-AUC | Best Hyperparameters |
| :--- | :---: | :---: | :--- |
| **LogisticRegression** | **0.6799** | **0.2926** | `solver='liblinear'`, `C=5.0` |
| **XGBoost** | 0.6754 | 0.2919 | `n_estimators=400`, `max_depth=3`, `learning_rate=0.01`, `subsample=0.85`, `colsample_bytree=0.7`, `min_child_weight=1`, `reg_lambda=5.0` |
| **RandomForest** | 0.6736 | 0.2922 | `n_estimators=350`, `max_depth=None`, `min_samples_split=20`, `min_samples_leaf=8`, `max_features=0.4` |

**Selected Best Model (by Train CV ROC-AUC):** `LogisticRegression`

---

## 3. Classification Threshold Optimization (OOF Train Predictions)

Using out-of-fold (`cross_val_predict`) probabilities on `X_train` (no test data touched):
- **Optimal Threshold (max OOF F1):** `0.55`
- **OOF Metrics at `0.55`:** `F1 = 0.3557`, `Precision = 0.2729`, `Recall = 0.5106`

---

## 4. Holdout Test Set Evaluation (1,916 rows, 307 defaults)

| Model | Threshold | ROC-AUC | PR-AUC | Precision (C1) | Recall (C1) | F1 (C1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **LogisticRegression** | `0.50` | **0.6794** | **0.2873** | 0.2447 | **0.5993** | **0.3475** |
| **LogisticRegression** | `0.55` | **0.6794** | **0.2873** | 0.2564 | 0.4560 | 0.3283 |
| **XGBoost** | `0.50` | 0.6643 | 0.2809 | 0.2465 | 0.5765 | 0.3454 |
| **RandomForest** | `0.50` | 0.6604 | 0.2700 | **0.2995** | 0.2117 | 0.2481 |

**Confusion Matrix — `LogisticRegression` (`th=0.55`):** `[[1203, 406], [167, 140]]` (`TN=1,203`, `FP=406`, `FN=167`, `TP=140`).

> [!NOTE]
> While `LogisticRegression` + engineered features improved 5-fold CV ROC-AUC (`0.6770` → `0.6799`), on the 1,916-row holdout split the Phase 3 raw-feature baseline (`0.6844`) and default threshold `0.50` (`F1=0.3475` vs `0.3283` at `0.55`) scored slightly higher due to finite-sample test variance on 307 positive cases. In credit-default screening where missing defaults (`FN`) is costly, `th=0.50` (higher recall `59.93%`) or `th=0.55` (higher precision `25.64%`, fewer false alarms) should be chosen based on business cost.

---

## 5. Top 10 Most Important Features (`LogisticRegression` $|\beta|$)

1. `int.rate` (`2.1443`)
2. `fico_x_int_rate` (`1.9216`)
3. `fico` (`0.8425`)
4. `purpose_small_business` (`0.5768`)
5. `purpose_credit_card` (`0.4329`)
6. `purpose_major_purchase` (`0.4041`)
7. `purpose_debt_consolidation` (`0.2124`)
8. `log.annual.inc` (`0.2074`)
9. `purpose_home_improvement` (`0.1922`)
10. `inq.last.6mths` (`0.1571`)

---

## 6. Saved Phase 4 Artifacts

- **Feature Engineering Module:** [`src/features.py`](../src/features.py)
- **Phase 4 Script:** [`scripts/phase4_model_comparison_tuning.py`](../scripts/phase4_model_comparison_tuning.py)
- **Best Model Pipeline:** [`models/phase4_best_model_pipeline.joblib`](../models/phase4_best_model_pipeline.joblib)
- **Metrics JSON:** [`metrics/phase4_model_comparison_metrics.json`](../metrics/phase4_model_comparison_metrics.json)
- **Plots (`reports/figures/`):**
  - `phase4_roc_curves.png`
  - `phase4_pr_curves.png`
  - `phase4_threshold_tuning.png`
  - `phase4_feature_importance.png`
  - `phase4_confusion_matrix_best.png`
