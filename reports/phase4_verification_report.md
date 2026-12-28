# Phase 4 Verification Audit Report

**Date:** 2026-12-26  
**Audit Script:** [`scripts/phase4_audit.py`](../scripts/phase4_audit.py)  
**Overall Verdict:** **PASS (8 / 8 Checks Verified, 0 Issues Found)**  
**Phase 1–3 Preservation:** Verified Intact  

---

## Audit Checklist & Empirical Verification

| # | Audit Criterion | Status | Verification Evidence |
| :-: | :--- | :---: | :--- |
| 1 | **All saved model files & plots exist and are non-empty** | **PASS** | Verified `models/phase4_best_model_pipeline.joblib`, `metrics/phase4_model_comparison_metrics.json`, `reports/phase4_model_comparison_report.md`, `src/features.py`, `scripts/phase4_model_comparison_tuning.py`, and all 5 PNG plots in `reports/figures/`. |
| 2 | **Best model loads successfully** | **PASS** | `joblib.load("models/phase4_best_model_pipeline.joblib")` loaded `Pipeline(preprocessor -> LogisticRegression)`. |
| 3 | **Pipeline works on unseen test data** | **PASS** | Predicted probabilities for all 1,916 `X_test` rows (`[0, 1]` range) and cleanly handled a synthetic row with an unseen `purpose` category (`"unseen_custom_category"`). |
| 4 | **No data leakage** | **PASS** | `not.fully.paid` absent from all 28 transformed features; `StandardScaler.mean_` matches `X_train` engineered means to `1e-10` and differs from full-dataset means; `input.csv`/`output.csv` excluded. |
| 5 | **Metrics & confusion matrices verified** | **PASS** | Recomputed `ROC-AUC`, `PR-AUC`, `Precision`, `Recall`, `F1`, and confusion matrices at `th=0.50` and `th=0.55` from `predict_proba(X_test)[:, 1]`; exact match to `1e-12`. |
| 6 | **Model comparison & best model identified** | **PASS** | See comparison table below. |
| 7 | **Reproducibility confirmed** | **PASS** | Fresh `Pipeline` re-fit with `best_params` (`C=5.0`, `solver='liblinear'`, `random_state=42`) reproduced identical `X_test` probabilities (`max diff <= 1e-12`). |
| 8 | **Previous Phase 1–3 files not overwritten** | **PASS** | All Phase 2 and Phase 3 scripts, models, metrics, and reports exist, and `baseline_logreg_pipeline.joblib` still reproduces `0.6844` ROC-AUC on `X_test`. |

---

## Model Comparison Summary (All Trained Models)

| Phase & Model | Threshold | CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Test Precision (C1) | Test Recall (C1) | Test F1 (C1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Phase 3: LogisticRegression (Raw)** | 0.50 | 0.6770 | **0.6844** | **0.3029** | 0.2401 | 0.5733 | 0.3385 |
| **Phase 4: LogisticRegression (Tuned + Eng.)** | 0.50 | **0.6799** | 0.6794 | 0.2873 | 0.2447 | **0.5993** | **0.3475** |
| **Phase 4: LogisticRegression (Tuned + Eng.)** | 0.55 | **0.6799** | 0.6794 | 0.2873 | 0.2564 | 0.4560 | 0.3283 |
| **Phase 4: XGBoost (Tuned + Eng.)** | 0.50 | 0.6754 | 0.6643 | 0.2809 | 0.2465 | 0.5765 | 0.3454 |
| **Phase 4: RandomForest (Tuned + Eng.)** | 0.50 | 0.6736 | 0.6604 | 0.2700 | **0.2995** | 0.2117 | 0.2481 |

### Actual Best-Performing Model Assessment
- **Best by Leakage-Free Train CV (Model Selection Criterion):** **Phase 4 Tuned LogisticRegression** (`CV ROC-AUC = 0.6799`, `CV PR-AUC = 0.2926`), which also achieved the highest holdout **F1 (`0.3475`)** and **Recall (`59.93%`)** at `th=0.50`.
- **Holdout Test Variance Note:** On the 1,916-row holdout test set, Phase 3's raw-feature `LogisticRegression` scored slightly higher on `Test ROC-AUC` (`0.6844` vs `0.6794`) and `Test PR-AUC` (`0.3029` vs `0.2873`), while `th=0.50` outperformed `th=0.55` on test F1 (`0.3475` vs `0.3283`). Keeping **Phase 4 Tuned LogisticRegression (`th=0.50` for higher recall, or `th=0.55` for higher precision)** is well-justified by 5-fold CV, and both Phase 3 and Phase 4 pipelines remain saved and reproducible.

---

## Conclusion

- **Issues Found:** None.
- **Readiness:** Phase 4 is fully verified and ready for **Phase 5 (Final Model Packaging, Inference/Scoring Pipeline, Calibration/Explainability, or Deployment)** when you are ready to proceed.
