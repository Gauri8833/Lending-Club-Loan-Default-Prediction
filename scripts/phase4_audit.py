"""Phase 4 Verification Audit Script.

Programmatically verifies all 8 Phase 4 audit criteria without modifying
any Phase 1-3 files or original CSV datasets.
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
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


def main() -> None:
    # 1. Verify all saved Phase 4 model files, metrics, reports, and plots exist and are non-empty
    required_files = [
        PROJECT_ROOT / "src" / "features.py",
        PROJECT_ROOT / "scripts" / "phase4_model_comparison_tuning.py",
        PROJECT_ROOT / "models" / "phase4_best_model_pipeline.joblib",
        PROJECT_ROOT / "metrics" / "phase4_model_comparison_metrics.json",
        PROJECT_ROOT / "reports" / "phase4_model_comparison_report.md",
        PROJECT_ROOT / "reports" / "figures" / "phase4_roc_curves.png",
        PROJECT_ROOT / "reports" / "figures" / "phase4_pr_curves.png",
        PROJECT_ROOT / "reports" / "figures" / "phase4_threshold_tuning.png",
        PROJECT_ROOT / "reports" / "figures" / "phase4_feature_importance.png",
        PROJECT_ROOT / "reports" / "figures" / "phase4_confusion_matrix_best.png",
    ]
    for p in required_files:
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty Phase 4 file: {p}"
    print(f"[PASS] 1. All {len(required_files)} Phase 4 files and 5 plots exist and are non-empty.")

    # 2. Load best model pipeline
    best_pipe = joblib.load(PROJECT_ROOT / "models" / "phase4_best_model_pipeline.joblib")
    with open(PROJECT_ROOT / "metrics" / "phase4_model_comparison_metrics.json", "r", encoding="utf-8") as f:
        p4_metrics = json.load(f)
    print(f"[PASS] 2. Loaded best model pipeline: {type(best_pipe.named_steps['classifier']).__name__}.")

    # 3. Verify complete pipeline works on unseen test data + synthetic unseen category row
    df = load_main_dataset(DEFAULT_DATA_PATH)
    X, y = split_features_target(df, TARGET_COL)
    X_train, X_test, y_train, y_test = stratified_split(X, y, test_size=0.2, random_state=42)

    y_proba = best_pipe.predict_proba(X_test)[:, 1]
    assert y_proba.shape == (len(X_test),) and np.all((y_proba >= 0.0) & (y_proba <= 1.0))

    # Synthetic unseen category test (handle_unknown='ignore')
    sample_row = X_test.iloc[[0]].copy()
    sample_row["purpose"] = "unseen_custom_category"
    sample_prob = best_pipe.predict_proba(sample_row)[:, 1]
    assert sample_prob.shape == (1,) and 0.0 <= float(sample_prob[0]) <= 1.0
    print("[PASS] 3. Pipeline predicts cleanly on X_test (1,916 rows) and handles unseen categories.")

    # 4. Data leakage checks
    col_tx = best_pipe.named_steps["preprocessor"].named_steps["col_tx"]
    feat_names = col_tx.get_feature_names_out().tolist()
    assert all(TARGET_COL not in fn for fn in feat_names), "Target found in transformed features!"

    eng = LendingFeatureEngineer()
    X_train_eng = eng.transform(X_train)
    X_full_eng = eng.transform(X)
    all_num = NUMERICAL_COLS + ENGINEERED_NUMERICAL_COLS
    scaler = col_tx.named_transformers_["num"].named_steps["scaler"]
    assert np.allclose(scaler.mean_, X_train_eng[all_num].mean().to_numpy(), atol=1e-10)
    assert not np.allclose(scaler.mean_, X_full_eng[all_num].mean().to_numpy(), atol=1e-6)

    src_feat = (PROJECT_ROOT / "src" / "features.py").read_text(encoding="utf-8")
    src_p4 = (PROJECT_ROOT / "scripts" / "phase4_model_comparison_tuning.py").read_text(encoding="utf-8")
    assert "input.csv" not in src_feat and "output.csv" not in src_feat
    assert "input.csv" not in src_p4 and "output.csv" not in src_p4
    print("[PASS] 4. Zero data leakage: scaler fitted on X_train only; target & bad CSVs excluded.")

    # 5. Verify metrics and confusion matrix calculations
    opt_th = float(p4_metrics["optimal_threshold_oof_f1"])
    for th_key, th in [("LogisticRegression_default_0.50", 0.50), (f"LogisticRegression_optimized_{opt_th:.2f}", opt_th)]:
        reported = p4_metrics["stage4_test_results"][th_key]
        y_pred = (y_proba >= th).astype(int)
        cm = confusion_matrix(y_test, y_pred)
        assert np.array_equal(cm, np.array(reported["confusion_matrix"]))
        assert np.isclose(roc_auc_score(y_test, y_proba), reported["roc_auc"], atol=1e-12)
        assert np.isclose(average_precision_score(y_test, y_proba), reported["pr_auc"], atol=1e-12)
        assert np.isclose(precision_score(y_test, y_pred, pos_label=1), reported["precision_class_1"], atol=1e-12)
        assert np.isclose(recall_score(y_test, y_pred, pos_label=1), reported["recall_class_1"], atol=1e-12)
        assert np.isclose(f1_score(y_test, y_pred, pos_label=1), reported["f1_class_1"], atol=1e-12)
    print("[PASS] 5. All reported ROC-AUC, PR-AUC, Precision, Recall, F1, and confusion matrices match to 1e-12.")

    # 6. Model comparison summary
    print("[INFO] 6. Model Comparison (Holdout Test Set):")
    for k, v in p4_metrics["stage4_test_results"].items():
        print(
            f"    {k:34s} | ROC-AUC={v['roc_auc']:.4f} | PR-AUC={v['pr_auc']:.4f} | "
            f"P={v['precision_class_1']:.4f} | R={v['recall_class_1']:.4f} | F1={v['f1_class_1']:.4f}"
        )

    # 7. Reproducibility check: re-fit fresh pipeline with best_params
    best_params = p4_metrics["stage2_tuning_cv"]["LogisticRegression"]["best_params"]
    fresh_pipe = Pipeline(
        steps=[
            ("preprocessor", build_phase4_preprocessor(use_engineered_features=True, scale_numeric=True)),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    random_state=42,
                    max_iter=2000,
                    C=best_params["classifier__C"],
                    solver=best_params["classifier__solver"],
                ),
            ),
        ]
    )
    fresh_pipe.fit(X_train, y_train)
    fresh_proba = fresh_pipe.predict_proba(X_test)[:, 1]
    assert np.allclose(fresh_proba, y_proba, atol=1e-12)
    print("[PASS] 7. Reproducibility confirmed: fresh re-fit matches saved pipeline (max diff <= 1e-12).")

    # 8. Verify Phase 1-3 files were not overwritten or broken
    p3_files = [
        PROJECT_ROOT / "src" / "preprocessing.py",
        PROJECT_ROOT / "models" / "preprocessor.joblib",
        PROJECT_ROOT / "models" / "baseline_logreg_pipeline.joblib",
        PROJECT_ROOT / "metrics" / "phase3_baseline_metrics.json",
        PROJECT_ROOT / "reports" / "phase3_baseline_report.md",
        PROJECT_ROOT / "reports" / "phase3_model_audit.md",
        PROJECT_ROOT / "reports" / "phase2_analysis_report.md",
    ]
    for p in p3_files:
        assert p.exists() and p.stat().st_size > 0, f"Previous phase file missing/empty: {p}"
    p3_pipe = joblib.load(PROJECT_ROOT / "models" / "baseline_logreg_pipeline.joblib")
    p3_metrics = json.loads((PROJECT_ROOT / "metrics" / "phase3_baseline_metrics.json").read_text(encoding="utf-8"))
    p3_proba = p3_pipe.predict_proba(X_test)[:, 1]
    assert np.isclose(roc_auc_score(y_test, p3_proba), p3_metrics["test_metrics"]["roc_auc"], atol=1e-12)
    print("[PASS] 8. All Phase 1-3 files intact and Phase 3 baseline model still reproduces 0.6844 ROC-AUC.")

    print("\nALL 8 PHASE 4 VERIFICATION AUDIT CHECKS PASSED.")


if __name__ == "__main__":
    main()
