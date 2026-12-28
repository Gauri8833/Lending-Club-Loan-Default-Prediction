# Phase 5: Explainable AI (XAI) Report — SHAP Analysis

**Date:** 2026-12-27  
**SHAP Version:** `0.51.0` (`shap.LinearExplainer`)  
**Background Set:** `X_train` (7,662 rows) | **Explained Set:** `X_test` (1,916 rows)  
**Models Explained:**
- **Phase 4 Tuned `LogisticRegression`:** `models/phase4_best_model_pipeline.joblib` (28 features)
- **Phase 3 Baseline `LogisticRegression`:** `models/baseline_logreg_pipeline.joblib` (19 features)

*(All Phase 1–4 models, metrics, scripts, and original CSVs were preserved untouched.)*

---

## 1. Global Feature Importance Analysis (Phase 4 Tuned Model)

Top 10 features ranked by **Mean $|\text{SHAP}|$** (average magnitude of impact on predicted log-odds across 1,916 test borrowers):

| Rank | Feature | Mean $|\text{SHAP}|$ | Business Meaning |
| :-: | :--- | :---: | :--- |
| 1 | `int.rate` | `1.7433` | Loan interest rate (pricing of borrower risk) |
| 2 | `fico_x_int_rate` | `1.5268` | Interaction between FICO credit score and interest rate |
| 3 | `fico` | `0.7009` | Borrower FICO credit score |
| 4 | `log.annual.inc` | `0.1582` | Log-transformed annual income |
| 5 | `purpose_credit_card` | `0.1098` | Loan purpose: credit card refinancing |
| 6 | `inq.last.6mths` | `0.1089` | Credit inquiries in the past 6 months |
| 7 | `credit.policy` | `0.1054` | Whether borrower meets Lending Club underwriting policy |
| 8 | `purpose_debt_consolidation` | `0.1020` | Loan purpose: debt consolidation |
| 9 | `installment_to_income` | `0.1017` | Monthly installment relative to monthly income |
| 10 | `has_derogatory` | `0.1010` | Indicator of prior delinquencies (`delinq.2yrs > 0`) or public records (`pub.rec > 0`) |

### Saved Global & Dependence Plots
- **Global Bar Plot:** [`figures/phase5_global_bar_phase4.png`](figures/phase5_global_bar_phase4.png)
- **Summary Beeswarm Plot:** [`figures/phase5_summary_beeswarm_phase4.png`](figures/phase5_summary_beeswarm_phase4.png)
- **Dependence Plots:**
  - [`figures/phase5_dependence_int_rate.png`](figures/phase5_dependence_int_rate.png)
  - [`figures/phase5_dependence_fico.png`](figures/phase5_dependence_fico.png)
  - [`figures/phase5_dependence_inq_last_6mths.png`](figures/phase5_dependence_inq_last_6mths.png)

---

## 2. Most Influential Factors Associated with Loan Default Risk

Across both Phase 3 and Phase 4 models, the primary drivers of default risk are:
1. **Credit Quality & Pricing (`fico`, `int.rate`, `fico_x_int_rate`):** Lower FICO scores and higher interest rates strongly increase predicted default risk.
2. **Recent Credit Hunger (`inq.last.6mths`, `log_inq_last_6mths`):** Frequent credit inquiries in the last 6 months sharply push predictions toward default.
3. **Underwriting Policy & Derogatory History (`credit.policy`, `has_derogatory`, `delinq.2yrs`):** Failing Lending Club's credit policy (`credit.policy = 0`) or having prior delinquencies/public records increases default risk.
4. **Income & Repayment Burden (`log.annual.inc`, `installment_to_income`, `installment`):** Lower income and higher monthly payment-to-income ratios elevate risk.
5. **Loan Purpose & Utilization (`purpose_small_business`, `purpose_credit_card`, `revol.util`):** `small_business` loans and high revolving credit utilization carry higher default risk, whereas `credit_card` refinancing is associated with lower risk.

---

## 3. Individual Borrower Explanations (Plain-English & SHAP Waterfall)

Base expected log-odds across `X_train`: **`-0.1872`**.

### A. High-Risk Borrower Example — Test Row `#1562`
- **Predicted Default Probability:** **`89.09%`** (`log-odds = +2.100`, **Actual = `1` / Default**)
- **Profile:** `fico = 667`, `int.rate = 13.55%`, `inq.last.6mths = 15`, `credit.policy = 0`, `installment = $485.63`, `log.annual.inc = 10.33` (~`$30,680/yr`), `revol.util = 52.2%`, `purpose = debt_consolidation`.
- **Top Risk-Increasing SHAP Drivers:**
  - `fico` (`667`): `+1.000`
  - `inq.last.6mths` (`15` inquiries): `+0.984`
  - `fico_x_int_rate`: `+0.560`
  - `installment_to_income`: `+0.386`
  - `log_inq_last_6mths`: `+0.359`
- **Plain-English Explanation:** *This application is classified as **High Risk** primarily because the borrower has a sub-prime FICO score (`667`), an unusually high number of recent credit inquiries (`15` in the last 6 months), a heavy monthly installment relative to annual income, and does not meet Lending Club's standard underwriting policy (`credit.policy = 0`).*
- **Waterfall Plot:** [`figures/phase5_waterfall_high_risk_borrower.png`](figures/phase5_waterfall_high_risk_borrower.png)

### B. Low-Risk Borrower Example — Test Row `#1810`
- **Predicted Default Probability:** **`6.68%`** (`log-odds = -2.637`, **Actual = `0` / Fully Paid**)
- **Profile:** `fico = 812`, `int.rate = 7.43%`, `inq.last.6mths = 0`, `credit.policy = 1`, `installment = $155.38`, `log.annual.inc = 11.16` (~`$70,000/yr`), `dti = 4.56%`, `revol.util = 1.0%`, `purpose = credit_card`.
- **Net Risk-Decreasing SHAP Drivers:**
  - `fico_x_int_rate` (`-3.012`) + `fico` (`-2.222`) vs `int.rate` (`+3.776`) → **net `-1.458`** (prime credit & low-rate profile)
  - `purpose_credit_card`: `-0.364`
  - `revol.util` (`1.0%`): `-0.155`
  - `installment_to_income`: `-0.120`
- **Plain-English Explanation:** *This application is classified as **Low Risk** because the borrower has an excellent FICO score (`812`), a very low interest rate (`7.43%`), near-zero revolving credit utilization (`1.0%`), zero recent credit inquiries, low debt-to-income (`4.56%`), and is refinancing credit card debt with a modest monthly payment.*
- **Waterfall Plot:** [`figures/phase5_waterfall_low_risk_borrower.png`](figures/phase5_waterfall_low_risk_borrower.png)

---

## 4. Phase 3 Baseline vs. Phase 4 Tuned Model — XAI Comparison

- **Comparison Plot:** [`figures/phase5_phase3_vs_phase4_global_comparison.png`](figures/phase5_phase3_vs_phase4_global_comparison.png)

| Aspect | Phase 3 Baseline (Raw, 19 cols, `C=1.0`) | Phase 4 Tuned (Engineered, 28 cols, `C=5.0`) |
| :--- | :--- | :--- |
| **Top 3 Global SHAP Features** | `fico` (`0.2626`), `log.annual.inc` (`0.2011`), `installment` (`0.1845`) | `int.rate` (`1.7433`), `fico_x_int_rate` (`1.5268`), `fico` (`0.7009`) |
| **Interpretability Characteristic** | Clean, well-separated additive attributions (`0.03–0.26` range); no collinear interaction terms. | `int.rate` and `fico_x_int_rate` are strongly collinear, causing large opposing SHAP values (e.g., `+3.78` vs `-3.01` on row `#1810`) that partially cancel out. |
| **Key Takeaway** | Better individual feature attribution clarity when explaining single features to non-technical stakeholders. | Slightly higher 5-fold CV ROC-AUC (`0.6799` vs `0.6770`), but `fico`, `int.rate`, and `fico_x_int_rate` should be interpreted **jointly** as a credit-pricing group. |

---

## 5. Verification Status

- `phase5_xai/phase5_shap_analysis.py` executed with **exit code 0** and zero errors.
- All **8 PNG plots** and `phase5_xai_metrics.json` were generated in `phase5_xai/` without modifying any Phase 1–4 files or original CSVs.
