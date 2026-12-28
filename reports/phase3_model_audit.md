# Phase 3 Technical Model Audit Report

**Date:** 2026-12-26  
**Audit Script:** [`scripts/phase3_audit.py`](../scripts/phase3_audit.py)  
**Overall Verdict:** **PASS (10 / 10 Checks Verified, 0 Issues Found)**  
**Original Datasets:** Untouched / Unmodified  

---

## Audit Checklist & Empirical Verification

| # | Audit Criterion | Status | Verification Evidence |
| :-: | :--- | :---: | :--- |
| 1 | **Model is Logistic Regression** | **PASS** | Inspected `models/baseline_logreg_pipeline.joblib`: `classifier` is `LogisticRegression(class_weight='balanced', random_state=42, max_iter=1000)`. |
| 2 | **80:20 stratified train/test split** | **PASS** | `X_train`: 7,662 rows (80.00%, Class 1 rate = `16.00%`); `X_test`: 1,916 rows (20.00%, Class 1 rate = `16.02%`). |
| 3 | **`random_state=42` used consistently** | **PASS** | Verified `random_state=42` in `stratified_split`, `LogisticRegression`, `StratifiedKFold`, and `metrics/phase3_baseline_metrics.json`. |
| 4 | **Preprocessing fitted only on training data** | **PASS** | `StandardScaler.mean_` in `models/preprocessor.joblib` matches `X_train` numerical means to `1e-10` and differs from full-dataset means. |
| 5 | **No target leakage** | **PASS** | `not.fully.paid` is absent from `X` and from all 19 `preprocessor.get_feature_names_out()` columns. |
| 6 | **`input.csv` and `output.csv` excluded** | **PASS** | Verified neither `src/preprocessing.py` nor `scripts/phase3_baseline_logreg.py` references `input.csv` or `output.csv`; only `loan_data (2).csv` is loaded. |
| 7 | **Confusion matrix matches reported metrics** | **PASS** | From `[[1052, 557], [131, 176]]`: Precision = `176/733 = 0.2401`, Recall = `176/307 = 0.5733`, F1 = `0.3385` — exact match to `phase3_baseline_metrics.json`. |
| 8 | **ROC-AUC and PR-AUC calculated correctly** | **PASS** | Recomputed from `saved_pipeline.predict_proba(X_test)[:, 1]`: `ROC-AUC = 0.6844`, `PR-AUC = 0.3029` (exact match to `1e-12`). |
| 9 | **All model & preprocessing files saved** | **PASS** | Verified existence and non-zero size of `models/preprocessor.joblib`, `models/baseline_logreg_pipeline.joblib`, `metrics/phase3_baseline_metrics.json`, and `reports/phase3_baseline_report.md`. |
| 10 | **Exact reproducibility confirmed** | **PASS** | Fresh `Pipeline` re-fit on `X_train, y_train` reproduced identical `X_test` predicted probabilities (`max diff <= 1e-12`). |

---

## Conclusion & Recommendation

- **Problems Found:** None. All 10 audit checks passed cleanly.
- **Readiness:** Phase 3 is fully verified and ready for **Phase 4 (Feature Engineering, Model Comparison & Hyperparameter Tuning)**.
