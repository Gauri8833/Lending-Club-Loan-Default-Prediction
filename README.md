# Lending Club Loan Default Prediction

An end-to-end, leakage-free, and explainable Machine Learning project predicting whether a Lending Club borrower will default (`not.fully.paid = 1`) using origination-time credit and financial features.

---

## Project Overview

- **Objective:** Predict loan default risk (`not.fully.paid`: `0` = Fully Paid, `1` = Not Fully Paid) on **9,578** Lending Club loans (`16.01%` default rate).
- **Dataset Information:** Uses `loan_data (2).csv` (`9,578 rows × 14 columns`, `0` missing values, `0` duplicates).
  > **Data Integrity Note:** Raw datasets are excluded from GitHub via `.gitignore`. Place `loan_data (2).csv` locally at `C:\Lending-Club-Loan-Default-Prediction\Lending_Dataset\loan_data (2).csv` before running the scripts. `input.csv` and `output.csv` are excluded from all pipelines because Phase 2 auditing revealed `input.csv` col 12 leaks `not.fully.paid` and `output.csv` col 0 encodes `purpose == 'small_business'`.
- **Selected Final Model:** **Phase 4 Tuned `LogisticRegression`** (`class_weight='balanced'`, `C=5.0`, `solver='liblinear'`) with 9 domain-engineered features, selected via **5-Fold Stratified Cross-Validation** (`CV ROC-AUC = 0.6799`, `CV PR-AUC = 0.2926`).

---

## Technologies Used

- **Language:** Python 3.14
- **Data & Numerics:** `pandas==2.3.3`, `numpy==2.4.3`, `joblib==1.5.3`
- **Machine Learning:** `scikit-learn==1.8.0`, `xgboost==3.2.0`
- **Explainable AI (XAI):** `shap==0.51.0` (`LinearExplainer`)
- **Visualization:** `matplotlib==3.10.8`

---

## Project Structure

```text
Lending-Club-Loan-Default-Prediction/
├── .gitignore                        # Excludes Lending_Dataset/, *.csv, .venv/, __pycache__/, secrets
├── README.md                         # Project documentation & execution guide
├── requirements.txt                  # Pinned Python dependencies
├── src/
│   ├── __init__.py                   # Package marker
│   ├── preprocessing.py              # Data loading, stratified 80:20 split, ColumnTransformer
│   └── features.py                   # LendingFeatureEngineer (9 origination-time features)
├── scripts/
│   ├── phase2_dataset_analysis.py    # Phase 2 EDA, outlier & leakage checks
│   ├── phase3_baseline_logreg.py     # Phase 3 Logistic Regression baseline
│   ├── phase3_audit.py               # Phase 3 10-point technical audit
│   ├── phase4_model_comparison_tuning.py  # Phase 4 LR, RF, XGBoost CV + tuning + threshold opt
│   ├── phase4_audit.py               # Phase 4 8-point verification audit
│   ├── phase4_selection_diagnostics.py    # CV-only ablation (features, C, class_weight)
│   └── phase5_final_audit.py         # Phase 5 end-to-end audit & finalization
├── phase5_xai/
│   ├── phase5_shap_analysis.py       # Global, dependence, waterfall & Phase 3 vs 4 SHAP
│   ├── phase5_xai_metrics.json       # Structured SHAP attributions & borrower examples
│   ├── phase5_xai_report.md          # Detailed XAI report
│   └── figures/                      # 8 SHAP PNG visualizations
├── models/
│   ├── preprocessor.joblib           # Phase 3 fitted preprocessor
│   ├── baseline_logreg_pipeline.joblib    # Phase 3 baseline pipeline
│   ├── phase4_best_model_pipeline.joblib  # Phase 4 tuned best pipeline
│   ├── final_preprocessor.joblib     # Finalized preprocessor
│   └── final_model_pipeline.joblib   # Finalized production pipeline
├── metrics/
│   ├── phase3_baseline_metrics.json
│   ├── phase4_model_comparison_metrics.json
│   └── phase5_final_metrics.json
└── reports/
    ├── figures/                      # 5 Phase 4 plots + phase5_final_evaluation_summary.png
    ├── phase2_analysis_report.md
    ├── phase2_dataset_analysis_report.md
    ├── phase3_baseline_report.md
    ├── phase3_model_audit.md
    ├── phase4_model_comparison_report.md
    ├── phase4_verification_report.md
    ├── final_model_selection_report.md
    └── final_project_report.md       # Consolidated final project report
```

---

## Installation

```powershell
# 1. Clone the repository
git clone https://github.com/<your-username>/Lending-Club-Loan-Default-Prediction.git
cd Lending-Club-Loan-Default-Prediction

# 2. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Methodology & Model Performance

1. **Leakage-Free Pipeline:** Stratified 80:20 split (`7,662` train / `1,916` test, `random_state=42`) performed before fitting any `SimpleImputer`, `StandardScaler`, or `OneHotEncoder(handle_unknown='ignore')`.
2. **5-Fold Stratified CV Comparison (`X_train`):**
   - **Phase 4 Tuned LogisticRegression:** `CV ROC-AUC = 0.6799`, `CV PR-AUC = 0.2926` *(Selected)*
   - **Phase 3 Baseline LogisticRegression:** `CV ROC-AUC = 0.6770`, `CV PR-AUC = 0.2908`
   - **Phase 4 Tuned XGBoost:** `CV ROC-AUC = 0.6754`, `CV PR-AUC = 0.2919`
   - **Phase 4 Tuned RandomForest:** `CV ROC-AUC = 0.6736`, `CV PR-AUC = 0.2922`
3. **Final Holdout Test Evaluation (`1,916` rows, `307` defaults):**
   - `ROC-AUC = 0.6794`, `PR-AUC = 0.2873`
   - **Threshold `0.50` (Recall-oriented):** `Precision = 0.2447`, `Recall = 0.5993`, `F1 = 0.3475`, `CM = [[1041, 568], [123, 184]]`
   - **Threshold `0.55` (OOF F1-tuned):** `Precision = 0.2564`, `Recall = 0.4560`, `F1 = 0.3283`, `CM = [[1203, 406], [167, 140]]`
4. **Top Default Risk Drivers (SHAP):** `int.rate`, `fico_x_int_rate`, `fico`, `log.annual.inc`, `purpose_credit_card`, `inq.last.6mths`, `credit.policy`, `installment_to_income`, and `has_derogatory`.

---

## Execution Instructions (All 5 Phases)

```powershell
# Phase 1 & 2: Dataset Inspection & Detailed Analysis
python scripts\phase2_dataset_analysis.py

# Phase 3: Preprocessing Pipeline, Baseline Logistic Regression & Audit
python scripts\phase3_baseline_logreg.py
python scripts\phase3_audit.py

# Phase 4: Feature Engineering, Model Comparison, Tuning, Audit & Selection Diagnostics
python scripts\phase4_model_comparison_tuning.py
python scripts\phase4_audit.py
python scripts\phase4_selection_diagnostics.py

# Phase 5: Explainable AI (SHAP) & Final Project Audit
python phase5_xai\phase5_shap_analysis.py
python scripts\phase5_final_audit.py
```
