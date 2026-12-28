# Final Model Selection Review Report (Pre-Phase 5)

**Date:** 2026-12-27  
**Diagnostic Script:** [`scripts/phase4_selection_diagnostics.py`](../scripts/phase4_selection_diagnostics.py)  
**Rule:** Model selection is based strictly on **5-Fold Stratified Cross-Validation (`X_train`, 7,662 rows)**. The holdout test set (`X_test`, 1,916 rows) was **never** used for hyperparameter tuning or model selection. All previous Phase 1–4 files are preserved intact.

---

## 1. Cross-Model Comparison (Phase 3 Baseline vs. All Phase 4 Models)

### A. Training 5-Fold Stratified CV Performance (`X_train`, Selection Basis)

| Model | Features | CV ROC-AUC | CV PR-AUC |
| :--- | :--- | :---: | :---: |
| **Phase 4 Tuned LogisticRegression** (`C=5.0, liblinear`) | Engineered (28 cols) | **0.6799** | **0.2926** |
| **Phase 3 Baseline LogisticRegression** (`C=1.0, lbfgs`) | Raw (19 cols) | 0.6770 | 0.2908 |
| **Phase 4 Tuned XGBoost** | Engineered (28 cols) | 0.6754 | 0.2919 |
| **Phase 4 Tuned RandomForest** | Engineered (28 cols) | 0.6736 | 0.2922 |

**CV Winner:** **Phase 4 Tuned `LogisticRegression`** leads on both **CV ROC-AUC (`0.6799`)** and **CV PR-AUC (`0.2926`)**.

### B. Holdout Test Set Performance (`X_test`, 1,916 rows, 307 defaults)

| Model | Threshold | Test ROC-AUC | Test PR-AUC | Precision (C1) | Recall (C1) | F1 (C1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Phase 3 Baseline LogisticRegression** | 0.50 | **0.6844** | **0.3029** | 0.2401 | 0.5733 | 0.3385 |
| **Phase 4 Tuned LogisticRegression** | 0.50 | 0.6794 | 0.2873 | 0.2447 | **0.5993** | **0.3475** |
| **Phase 4 Tuned LogisticRegression** | 0.55 | 0.6794 | 0.2873 | 0.2564 | 0.4560 | 0.3283 |
| **Phase 4 Tuned XGBoost** | 0.50 | 0.6643 | 0.2809 | 0.2465 | 0.5765 | 0.3454 |
| **Phase 4 Tuned RandomForest** | 0.50 | 0.6604 | 0.2700 | **0.2995** | 0.2117 | 0.2481 |

---

## 2. Why Phase 4 Logistic Regression Scored Slightly Lower Than Phase 3 on the Holdout Test Set

Although Phase 4 `LogisticRegression` **beat** Phase 3 on 5-fold CV (`0.6799` vs `0.6770` ROC-AUC; `0.2926` vs `0.2908` PR-AUC) and achieved higher holdout **Recall (`59.93%` vs `57.33%`)** and **F1 (`0.3475` vs `0.3385`)** at `th=0.50`, its holdout `ROC-AUC` (`0.6794` vs `0.6844`) and `PR-AUC` (`0.2873` vs `0.3029`) were slightly lower.

### Empirical CV-Only Ablation on `X_train` (`scripts/phase4_selection_diagnostics.py`)

| Configuration (`liblinear` except Phase 3) | CV ROC-AUC | CV PR-AUC | CV Precision | CV Recall | CV F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Raw + `balanced` + `C=1.0` (Phase 3) | 0.6770 | 0.2908 | 0.2443 | 0.5970 | 0.3466 |
| Eng + `balanced` + `C=1.0` | 0.6798 | 0.2934 | 0.2428 | 0.6125 | 0.3477 |
| Eng + `balanced` + `C=5.0` (Phase 4) | **0.6799** | 0.2926 | 0.2419 | **0.6150** | 0.3472 |
| Eng + `balanced` + `C=0.1` (Stronger Reg) | 0.6793 | 0.2936 | 0.2447 | 0.6085 | **0.3490** |
| Raw + `balanced` + `C=0.1` | 0.6772 | 0.2906 | 0.2436 | 0.5970 | 0.3459 |
| Eng + unweighted + `C=1.0` | 0.6795 | **0.2943** | **0.5429** | 0.0294 | 0.0556 |

### Root Causes Identified
1. **Finite-Sample Holdout Variance:** The 20% test split contains `1,916` rows (`307` defaults). A `0.0050` ROC-AUC difference (`0.6794` vs `0.6844`) is smaller than 1 standard deviation across CV folds (`± 0.0058`), meaning Phase 3 happened to get a slightly favorable single-split draw while Phase 4 is stronger across 5-fold CV (`7,662` rows).
2. **Feature Engineering & Collinearity:** Engineered features consistently improved CV ROC-AUC (`0.6770` → `0.6798`) and CV PR-AUC (`0.2908` → `0.2934`). However, some engineered features (`annual_inc = exp(log.annual.inc)`, `credit_line_years = days.with.cr.line / 365.25`, `fico_x_int_rate`) are collinear with raw features, adding variance in linear models.
3. **Regularization (`C=5.0` vs `C=1.0` / `C=0.1`):** Tuning selected `C=5.0` (weaker L2 regularization) because it edged out `C=1.0` on CV ROC-AUC by `0.0001` (`0.6799` vs `0.6798`), even though `C=0.1` had higher CV PR-AUC (`0.2936`) and F1 (`0.3490`). With collinear features, `C=5.0` increased coefficient magnitudes (`int.rate` $|\beta|=2.144$, `fico_x_int_rate` $|\beta|=1.922$) and slightly reduced holdout generalization.
4. **Class Imbalance (`class_weight="balanced"`):** Crucial for usable recall. Without class weighting, CV Recall drops from `61.25%` to `2.94%` (`F1 = 0.0556`) at the default `0.50` threshold.

---

## 3. Final Model Selection & Confirmed Holdout Performance

- **Selected Final Model:** **Phase 4 Tuned `LogisticRegression`** ([`models/phase4_best_model_pipeline.joblib`](../models/phase4_best_model_pipeline.joblib))
  - **Justification:** Best overall **5-Fold Stratified CV ROC-AUC (`0.6799`)** and **CV PR-AUC (`0.2926`)** across all Phase 3 and Phase 4 candidates, with zero test-set tuning.
  - **Confirmed Holdout Test Performance (`1,916` rows, `307` defaults):**
    - **Operating Point 1 (Default `th = 0.50`, Recall-focused):** `ROC-AUC = 0.6794`, `PR-AUC = 0.2873`, `Precision = 0.2447`, `Recall = 0.5993`, `F1 = 0.3475`.
    - **Operating Point 2 (OOF-tuned `th = 0.55`, Balanced/Precision-focused):** `ROC-AUC = 0.6794`, `PR-AUC = 0.2873`, `Precision = 0.2564`, `Recall = 0.4560`, `F1 = 0.3283` (`TN=1,203, FP=406, FN=167, TP=140`).
  - *(Note: Phase 3 `baseline_logreg_pipeline.joblib` remains preserved as a lightweight raw-feature benchmark.)*

Ready to proceed to **Phase 5** with `models/phase4_best_model_pipeline.joblib`.
