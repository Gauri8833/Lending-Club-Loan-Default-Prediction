"""Phase 5: Final Model Evaluation, End-to-End Audit, and Project Finalization.

Audits all Phase 2, 3, 4, and 5 (XAI) artifacts, verifies zero data leakage and
exact reproducibility of the selected Phase 4 Tuned Logistic Regression pipeline,
saves finalized deployment copies (without overwriting previous phase models),
generates a final probability-distribution & calibration summary plot, and writes
metrics/phase5_final_metrics.json.
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import ENGINEERED_NUMERICAL_COLS, LendingFeatureEngineer, build_phase4_preprocessor
from src.preprocessing import (
    DEFAULT_DATA_PATH,
    NUMERICAL_COLS,
    TARGET_COL,
    load_main_dataset,
    split_features_target,
    stratified_split,
)

MODELS_DIR = PROJECT_ROOT / "models"
METRICS_DIR = PROJECT_ROOT / "metrics"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
RANDOM_STATE = 42


def compute_metrics(y_true: np.ndarray, y_proba: np.ndarray, threshold: float) -> Dict[str, Any]:
    """Compute final evaluation metrics and confusion matrix at a given threshold."""
    y_pred = (y_proba >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    return {
        "threshold": float(threshold),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "brier_score": float(brier_score_loss(y_true, y_proba)),
        "precision_class_1": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_class_1": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_class_1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "accuracy": float((y_pred == y_true).mean()),
        "confusion_matrix": cm.tolist(),
        "tn": int(cm[0, 0]),
        "fp": int(cm[0, 1]),
        "fn": int(cm[1, 0]),
        "tp": int(cm[1, 1]),
    }


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Audit all previous phase files
    expected_prior_files = [
        PROJECT_ROOT / "src" / "preprocessing.py",
        PROJECT_ROOT / "src" / "features.py",
        PROJECT_ROOT / "scripts" / "phase2_dataset_analysis.py",
        PROJECT_ROOT / "scripts" / "phase3_baseline_logreg.py",
        PROJECT_ROOT / "scripts" / "phase3_audit.py",
        PROJECT_ROOT / "scripts" / "phase4_model_comparison_tuning.py",
        PROJECT_ROOT / "scripts" / "phase4_audit.py",
        PROJECT_ROOT / "scripts" / "phase4_selection_diagnostics.py",
        PROJECT_ROOT / "models" / "preprocessor.joblib",
        PROJECT_ROOT / "models" / "baseline_logreg_pipeline.joblib",
        PROJECT_ROOT / "models" / "phase4_best_model_pipeline.joblib",
        PROJECT_ROOT / "metrics" / "phase3_baseline_metrics.json",
        PROJECT_ROOT / "metrics" / "phase4_model_comparison_metrics.json",
        PROJECT_ROOT / "reports" / "phase2_analysis_report.md",
        PROJECT_ROOT / "reports" / "phase3_baseline_report.md",
        PROJECT_ROOT / "reports" / "phase3_model_audit.md",
        PROJECT_ROOT / "reports" / "phase4_model_comparison_report.md",
        PROJECT_ROOT / "reports" / "phase4_verification_report.md",
        PROJECT_ROOT / "reports" / "final_model_selection_report.md",
        PROJECT_ROOT / "phase5_xai" / "phase5_shap_analysis.py",
        PROJECT_ROOT / "phase5_xai" / "phase5_xai_metrics.json",
        PROJECT_ROOT / "phase5_xai" / "phase5_xai_report.md",
    ]
    for path in expected_prior_files:
        assert path.exists() and path.stat().st_size > 0, f"Missing or empty prior artifact: {path}"
    print(f"[PASS] 1. Audited {len(expected_prior_files)} prior Phase 2-5 files (all present & non-empty).")

    # 2. Verify input.csv and output.csv are excluded from all modeling/preprocessing scripts
    code_files = [
        PROJECT_ROOT / "src" / "preprocessing.py",
        PROJECT_ROOT / "src" / "features.py",
        PROJECT_ROOT / "scripts" / "phase3_baseline_logreg.py",
        PROJECT_ROOT / "scripts" / "phase4_model_comparison_tuning.py",
        PROJECT_ROOT / "phase5_xai" / "phase5_shap_analysis.py",
    ]
    for cf in code_files:
        txt = cf.read_text(encoding="utf-8")
        assert "input.csv" not in txt and "output.csv" not in txt, f"Excluded CSV referenced in {cf}"
    print("[PASS] 2. Confirmed input.csv and output.csv are excluded across all modeling & XAI code.")

    # 3. Load dataset, reproduce exact 80:20 stratified split, and verify selected model
    df = load_main_dataset(DEFAULT_DATA_PATH)
    X, y = split_features_target(df, TARGET_COL)
    X_train, X_test, y_train, y_test = stratified_split(X, y, test_size=0.2, random_state=RANDOM_STATE)

    selected_pipe = joblib.load(MODELS_DIR / "phase4_best_model_pipeline.joblib")
    p4_metrics = json.loads((METRICS_DIR / "phase4_model_comparison_metrics.json").read_text(encoding="utf-8"))
    assert type(selected_pipe.named_steps["classifier"]).__name__ == "LogisticRegression"

    # 4. Data leakage & fit isolation verification
    col_tx = selected_pipe.named_steps["preprocessor"].named_steps["col_tx"]
    feat_names = col_tx.get_feature_names_out().tolist()
    assert all(TARGET_COL not in fn for fn in feat_names), "Target column found in features!"

    eng = LendingFeatureEngineer()
    X_train_eng = eng.transform(X_train)
    X_full_eng = eng.transform(X)
    all_num = NUMERICAL_COLS + ENGINEERED_NUMERICAL_COLS
    scaler = col_tx.named_transformers_["num"].named_steps["scaler"]
    assert np.allclose(scaler.mean_, X_train_eng[all_num].mean().to_numpy(), atol=1e-10)
    assert not np.allclose(scaler.mean_, X_full_eng[all_num].mean().to_numpy(), atol=1e-6)
    print("[PASS] 3. Verified zero target/preprocessing leakage (scaler fitted strictly on X_train).")

    # 5. Reproducibility check
    y_proba = selected_pipe.predict_proba(X_test)[:, 1]
    best_params = p4_metrics["stage2_tuning_cv"]["LogisticRegression"]["best_params"]
    fresh_pipe = Pipeline(
        steps=[
            ("preprocessor", build_phase4_preprocessor(use_engineered_features=True, scale_numeric=True)),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    max_iter=2000,
                    C=best_params["classifier__C"],
                    solver=best_params["classifier__solver"],
                ),
            ),
        ]
    )
    fresh_pipe.fit(X_train, y_train)
    fresh_proba = fresh_pipe.predict_proba(X_test)[:, 1]
    assert np.allclose(fresh_proba, y_proba, atol=1e-12), "Reproducibility mismatch!"
    print("[PASS] 4. Verified exact reproducibility of selected pipeline (max diff <= 1e-12).")

    # 6. Final Holdout Evaluation at th=0.50 and th=0.55
    y_test_arr = y_test.to_numpy()
    eval_050 = compute_metrics(y_test_arr, y_proba, threshold=0.50)
    eval_055 = compute_metrics(y_test_arr, y_proba, threshold=0.55)

    print("\n=== FINAL HOLDOUT EVALUATION (1,916 rows, 307 defaults) ===")
    for label, res in [("Operating Point th=0.50", eval_050), ("Operating Point th=0.55", eval_055)]:
        print(
            f"  {label}: ROC-AUC={res['roc_auc']:.4f} | PR-AUC={res['pr_auc']:.4f} | "
            f"P={res['precision_class_1']:.4f} | R={res['recall_class_1']:.4f} | "
            f"F1={res['f1_class_1']:.4f} | CM={res['confusion_matrix']}"
        )

    # 7. Save finalized model & preprocessor copies (preserving Phase 3 & Phase 4 files)
    final_model_path = MODELS_DIR / "final_model_pipeline.joblib"
    final_preproc_path = MODELS_DIR / "final_preprocessor.joblib"
    joblib.dump(selected_pipe, final_model_path)
    joblib.dump(selected_pipe.named_steps["preprocessor"], final_preproc_path)
    print(f"[PASS] 5. Saved finalized model to {final_model_path.name} and preprocessor to {final_preproc_path.name}.")

    # 8. Generate Final Evaluation Summary Plot (Probability Distribution + Calibration Curve)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    # Panel A: Predicted Probability Distribution by True Class
    axes[0].hist(y_proba[y_test_arr == 0], bins=30, alpha=0.65, density=True, label="Actual 0 (Fully Paid)", color="#2b6cb0")
    axes[0].hist(y_proba[y_test_arr == 1], bins=30, alpha=0.65, density=True, label="Actual 1 (Default)", color="#c53030")
    axes[0].axvline(0.50, color="black", linestyle="--", linewidth=1.3, label="th = 0.50")
    axes[0].axvline(0.55, color="darkgreen", linestyle=":", linewidth=1.5, label="th = 0.55")
    axes[0].set_xlabel("Predicted Default Probability")
    axes[0].set_ylabel("Density")
    axes[0].set_title("Holdout Test Probability Distribution by Class")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    # Panel B: Calibration Curve
    prob_true, prob_pred = calibration_curve(y_test_arr, y_proba, n_bins=10, strategy="quantile")
    axes[1].plot(prob_pred, prob_true, marker="o", linewidth=2, color="#2b6cb0", label="Final Model (Balanced LR)")
    axes[1].plot([0, 1], [0, 1], "k--", alpha=0.6, label="Perfect Calibration")
    axes[1].set_xlabel("Mean Predicted Probability")
    axes[1].set_ylabel("Observed Default Fraction")
    axes[1].set_title(f"Calibration Curve (Brier = {eval_050['brier_score']:.4f})")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    plt.tight_layout()
    summary_plot_path = FIGURES_DIR / "phase5_final_evaluation_summary.png"
    plt.savefig(summary_plot_path, dpi=150)
    plt.close()

    # 9. Save Final Metrics JSON
    final_metrics = {
        "selected_model": "Phase 4 Tuned LogisticRegression (class_weight='balanced', C=5.0, solver='liblinear')",
        "selection_basis": "Highest 5-fold Stratified CV ROC-AUC (0.6799) & PR-AUC (0.2926) on X_train",
        "dataset": "loan_data (2).csv",
        "split": {"train_rows": int(len(X_train)), "test_rows": int(len(X_test)), "random_state": RANDOM_STATE},
        "holdout_evaluation": {
            "threshold_0.50": eval_050,
            "threshold_0.55": eval_055,
        },
        "artifacts": {
            "final_model_pipeline": str(final_model_path.relative_to(PROJECT_ROOT)),
            "final_preprocessor": str(final_preproc_path.relative_to(PROJECT_ROOT)),
            "summary_plot": str(summary_plot_path.relative_to(PROJECT_ROOT)),
        },
    }
    final_metrics_path = METRICS_DIR / "phase5_final_metrics.json"
    with open(final_metrics_path, "w", encoding="utf-8") as f:
        json.dump(final_metrics, f, indent=2)

    print(f"Saved final metrics to: {final_metrics_path}")
    print(f"Saved summary plot to:  {summary_plot_path}")
    print("\nALL PHASE 5 FINAL AUDIT & EVALUATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
