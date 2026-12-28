# Phase 2: Detailed Dataset Analysis Report — Lending Club Loan Default Prediction

**Date:** 2026-12-25  
**Source Directory:** `C:\Lending-Club-Loan-Default-Prediction\Lending_Dataset\`  
**Analysis Script:** [`scripts/phase2_dataset_analysis.py`](../scripts/phase2_dataset_analysis.py)  
**Status:** Inspection & Exploratory Analysis Complete (No models trained; original CSV files unmodified)

---

## 1. Exact Dataset Shapes

| File | Shape (`header=None`) | Shape (`header=0`) | Notes |
| :--- | :---: | :---: | :--- |
| `loan_data (2).csv` | — | **9,578 rows × 14 columns** | **Main raw dataset** (includes header row) |
| `input.csv` | **9,578 rows × 18 columns** | 9,577 rows × 18 columns | Headerless preprocessed feature matrix |
| `output.csv` | **9,578 rows × 2 columns** | 9,577 rows × 2 columns | Headerless binary indicator matrix |

---

## 2. Original Column Names (`loan_data (2).csv`)

1. `credit.policy` (`int64`)
2. `purpose` (`object`)
3. `int.rate` (`float64`)
4. `installment` (`float64`)
5. `log.annual.inc` (`float64`)
6. `dti` (`float64`)
7. `fico` (`int64`)
8. `days.with.cr.line` (`float64`)
9. `revol.bal` (`int64`)
10. `revol.util` (`float64`)
11. `inq.last.6mths` (`int64`)
12. `delinq.2yrs` (`int64`)
13. `pub.rec` (`int64`)
14. `not.fully.paid` (`int64`) — **Target Variable**

---

## 3. Feature Explanations (Plain English)

| Feature | Plain-English Meaning |
| :--- | :--- |
| `credit.policy` | `1` if the borrower meets Lending Club's credit underwriting criteria; `0` otherwise. |
| `purpose` | Stated reason for the loan (`debt_consolidation`, `credit_card`, `all_other`, `home_improvement`, `small_business`, `major_purchase`, `educational`). |
| `int.rate` | Annual interest rate on the loan as a decimal (e.g., `0.1189` = 11.89%). Riskier borrowers are assigned higher rates. |
| `installment` | Monthly payment owed by the borrower if the loan is funded (USD). |
| `log.annual.inc` | Natural logarithm (`ln`) of the borrower's self-reported annual income. |
| `dti` | Debt-to-income ratio (total monthly debt payments divided by monthly income, expressed as a percentage). |
| `fico` | Borrower's FICO credit score at loan origination. |
| `days.with.cr.line` | Number of days the borrower has had an active credit line. |
| `revol.bal` | Borrower's revolving credit balance (e.g., unpaid credit card balances at the end of the billing cycle). |
| `revol.util` | Revolving line utilization rate (% of available revolving credit currently being used; can exceed 100%). |
| `inq.last.6mths` | Number of credit inquiries by creditors in the last 6 months. |
| `delinq.2yrs` | Number of times the borrower was 30+ days past due on a payment in the past 2 years. |
| `pub.rec` | Number of derogatory public records (e.g., bankruptcies, tax liens, or judgments). |
| `not.fully.paid` | **Target variable**: `1` if the loan was not fully paid (default/charged off); `0` if fully paid. |

---

## 4. Target Variable Analysis (`not.fully.paid`)

- **Type:** Binary classification (`0` = Fully Paid, `1` = Not Fully Paid / Default)
- **Class Imbalance:** Moderate-to-significant imbalance (~5.25 : 1 ratio of Class 0 to Class 1).
- **Strongest Linear Correlations with `not.fully.paid`:**
  - `int.rate`: `+0.1596` (higher interest rates correlate with higher default)
  - `credit.policy`: `-0.1581` (meeting underwriting policy correlates with lower default)
  - `fico`: `-0.1497` (higher credit score correlates with lower default)
  - `inq.last.6mths`: `+0.1495` (more recent credit inquiries correlate with higher default)
  - `revol.util`: `+0.0821`

---

## 5. Class Counts and Percentages

| Class | Meaning | Count | Percentage |
| :---: | :--- | :---: | :---: |
| **0** | Fully Paid | 8,045 | **83.99%** |
| **1** | Not Fully Paid (Default) | 1,533 | **16.01%** |
| **Total** | | **9,578** | **100.00%** |

---

## 6. Missing Values

| File | Total Missing Values | Missing Percentage |
| :--- | :---: | :---: |
| `loan_data (2).csv` | 0 | 0.0000% |
| `input.csv` | 0 | 0.0000% |
| `output.csv` | 0 | 0.0000% |

All three files are 100% complete with no `NaN` or null entries.

---

## 7. Duplicate Records

| File | Exact Duplicate Rows | Notes |
| :--- | :---: | :--- |
| `loan_data (2).csv` | 0 | Also 0 duplicate feature rows when excluding `not.fully.paid`. |
| `input.csv` | 0 | All 9,578 feature rows are unique. |
| `output.csv` | 9,576 | Expected, since rows only take two binary pair values (`[0, 1]` or `[1, 0]`). |

---

## 8. Categorical vs. Numerical Columns

- **Categorical (1 column):** `purpose` (`object`), 7 unique categories:
  - `debt_consolidation`: 3,957 (41.31%)
  - `all_other`: 2,331 (24.34%)
  - `credit_card`: 1,262 (13.18%)
  - `home_improvement`: 629 (6.57%)
  - `small_business`: 619 (6.46%)
  - `major_purchase`: 437 (4.56%)
  - `educational`: 343 (3.58%)
- **Numerical (13 columns):**
  - Binary indicator (1 feature + 1 target): `credit.policy`, `not.fully.paid`
  - Discrete counts (3): `inq.last.6mths`, `delinq.2yrs`, `pub.rec`
  - Continuous / integer-valued credit metrics (8): `int.rate`, `installment`, `log.annual.inc`, `dti`, `fico`, `days.with.cr.line`, `revol.bal`, `revol.util`

---

## 9. Outlier Analysis (IQR Method on Numerical Features)

Using the $1.5 \times \text{IQR}$ rule on `loan_data (2).csv`:

| Feature | Min | Median | Mean | Max | Skew | Outliers | Outlier % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `revol.bal` | 0.00 | 8,596.00 | 16,913.96 | 1,207,359.00 | 11.16 | 780 | 8.14% |
| `days.with.cr.line` | 178.96 | 4,139.96 | 4,560.77 | 17,639.96 | 1.16 | 346 | 3.61% |
| `log.annual.inc` | 7.55 | 10.93 | 10.93 | 14.53 | 0.03 | 238 | 2.48% |
| `installment` | 15.67 | 268.95 | 319.09 | 940.14 | 0.91 | 236 | 2.46% |
| `int.rate` | 0.0600 | 0.1221 | 0.1226 | 0.2164 | 0.16 | 51 | 0.53% |
| `fico` | 612.00 | 707.00 | 710.85 | 827.00 | 0.47 | 6 | 0.06% |
| `dti` | 0.00 | 12.67 | 12.61 | 29.96 | 0.02 | 0 | 0.00% |
| `revol.util` | 0.00 | 46.30 | 46.80 | 119.00 | 0.06 | 0 | 0.00% |
| `inq.last.6mths` | 0.00 | 1.00 | 1.58 | 33.00 | 3.58 | 478 | 4.99% |
| `delinq.2yrs` | 0.00 | 0.00 | 0.16 | 13.00 | 6.06 | 1,120 | 11.69% |
| `pub.rec` | 0.00 | 0.00 | 0.06 | 5.00 | 5.13 | 559 | 5.84% |
| `credit.policy` | 0.00 | 1.00 | 0.80 | 1.00 | -1.54 | 1,868 | 19.50% |

**Key Observations:**
- `revol.bal` is heavily right-skewed (`skew = 11.16`, max `$1,207,359`) with 8.14% outliers.
- `delinq.2yrs`, `pub.rec`, and `inq.last.6mths` are zero-inflated count variables (so any non-zero value for `delinq.2yrs` or `pub.rec` is flagged by IQR, which is expected rather than a data error).
- `credit.policy` is binary (`0`/`1`), so `0`s are flagged by IQR only because Q1 = Q3 = 1.
- `revol.util` has values up to `119.0%` (valid credit over-limit utilization, not necessarily erroneous).

---

## 10. Row-by-Row Correspondence Check (`input.csv` & `output.csv` vs `loan_data (2).csv`)

**CRITICAL FINDING — DO NOT USE `input.csv` OR `output.csv` FOR MODELING:**

Row-by-row verification across all 9,578 rows revealed a severe column-slicing bug in how `input.csv` and `output.csv` were originally generated:
1. **`input.csv` columns 0–11** match the 12 numeric features of `loan_data (2).csv` (`credit.policy` through `pub.rec`) row-by-row.
2. **`input.csv` column 12** is **NOT** a `purpose` dummy — it is **literally `not.fully.paid` (the target variable)** for all 9,578 rows (`100%` exact match).
3. **`input.csv` columns 13–17** match 5 of the 7 one-hot `purpose` categories (`credit_card`, `debt_consolidation`, `educational`, `home_improvement`, `major_purchase`).
4. **`output.csv` column 0** is **NOT** `not.fully.paid` — it is **`(purpose == 'small_business')`** (619 ones, 8,959 zeros, `100%` exact match), and **`output.csv` column 1** is its complement `1 - col 0`.

**Conclusion:** `input.csv` and `output.csv` were created by an off-by-one/misindexed column slice on a one-hot-encoded table. Training on `input.csv` → `output.csv` would train a model to predict `purpose == 'small_business'` while leaking `not.fully.paid` inside the input features. **`loan_data (2).csv` must be used as the sole source of truth.**

---

## 11. Data Leakage Risks

1. **Pre-split CSV Leakage (Immediate):** Using `input.csv` directly leaks `not.fully.paid` in column 12. Mitigated by discarding `input.csv` and `output.csv` and building the pipeline directly from `loan_data (2).csv`.
2. **Preprocessing / Scaling Leakage:** Fitting `StandardScaler` / `RobustScaler`, `OneHotEncoder`, or outlier transformations on the full dataset before splitting into train/validation/test leaks test distribution statistics into training. All transformers must be fit **only on the training fold** inside a `sklearn.pipeline.Pipeline`.
3. **Class Imbalance Resampling Leakage:** If using SMOTE, ADASYN, or random oversampling/undersampling, applying resampling before `train_test_split` or outside cross-validation folds leaks synthetic/duplicated minority samples into validation/test sets. Resampling must occur **only inside training folds** (e.g., via `imblearn.pipeline.Pipeline`).
4. **Origination-Time Validity:** All 13 predictor features in `loan_data (2).csv` (`credit.policy`, `purpose`, `int.rate`, `installment`, `log.annual.inc`, `dti`, `fico`, `days.with.cr.line`, `revol.bal`, `revol.util`, `inq.last.6mths`, `delinq.2yrs`, `pub.rec`) are available at loan origination, so there is no post-origination target leakage in `loan_data (2).csv` itself.

---

## 12. Recommended Preprocessing Strategy

1. **Data Source:** Load `loan_data (2).csv` directly; ignore `input.csv` and `output.csv`.
2. **Train / Test Split:** Use **stratified splitting** (e.g., 80/20 `train_test_split(..., stratify=y, random_state=42)`) and **Stratified K-Fold CV** to preserve the 83.99% / 16.01% class ratio.
3. **Categorical Encoding:** Apply `OneHotEncoder(handle_unknown="ignore")` to `purpose` (7 categories).
4. **Skewed Features & Outliers:**
   - Do **not** drop outliers blindly (extreme `revol.bal`, `delinq.2yrs`, and `pub.rec` carry strong default risk signal).
   - For linear/neural/distance-based models (Logistic Regression, MLP, SVM): apply `np.log1p` transform to heavily right-skewed non-negative features (`revol.bal`, `inq.last.6mths`, `days.with.cr.line`, `installment`) and scale with `RobustScaler` or `StandardScaler` inside a `ColumnTransformer`.
   - For tree-based models (Random Forest, XGBoost, LightGBM, CatBoost): scaling is unnecessary; raw or log-transformed numeric features with one-hot `purpose` work well.
5. **Handling Class Imbalance:**
   - Evaluate with imbalance-aware metrics: **PR-AUC (Average Precision)**, **ROC-AUC**, **F1-score**, **Precision/Recall on Class 1**, and **Brier Score** (avoid relying on raw accuracy, since predicting all 0s already gives 83.99%).
   - Use `class_weight="balanced"` (or `scale_pos_weight ≈ 5.25` in XGBoost/LightGBM) and threshold tuning on validation folds rather than blindly oversampling.
