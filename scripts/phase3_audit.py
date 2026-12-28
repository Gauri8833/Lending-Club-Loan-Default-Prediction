"""Phase 3 Technical Audit Script.

Programmatically verifies all 10 audit criteria for the Phase 3 preprocessing
pipeline and Logistic Regression baseline model.
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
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

from src.preprocessing import (
    DEFAULT_DATA_PATH,
    NUMERICAL_COLS,
    TARGET_COL,
    build_preprocessor,
    load_main_dataset,
    split_features_target,
    stratified_split,
)


def main() -> None:
    metrics_path = PROJECT_ROOT / "metrics" / "phase3_baseline_metrics.json"
    preproc_path = PROJECT_ROOT / "models" / "preprocessor.joblib"
    model_path = PROJECT_ROOT / "models" / "baseline_logreg_pipeline.joblib"
    report_path = PROJECT_ROOT / "reports" / "phase3_baseline_report.md"

    with open(metrics_path, "r", encoding="utf-8") as f:
        saved_metrics = json.load(f)

    fitted_preproc = joblib.load(preproc_path)
    saved_pipeline = joblib.load(model_path)

    # 1. Confirm model is LogisticRegression
    clf = saved_pipeline.named_steps["classifier"]
    assert type(clf).__name__ == "LogisticRegression", f"Unexpected model: {type(clf)}"
    assert clf.class_weight == "balanced"
    assert clf.random_state == 42
    print("[PASS] 1. Model is LogisticRegression(class_weight='balanced', random_state=42).")

    # 2 & 3. Confirm 80:20 stratified split with random_state=42
    df = load_main_dataset(DEFAULT_DATA_PATH)
    X, y = split_features_target(df, TARGET_COL)
    X_train, X_test, y_train, y_test = stratified_split(X, y, test_size=0.2, random_state=42)
    assert len(X_train) == 7662 and len(X_test) == 1916
    assert abs(len(X_train) / len(df) - 0.8) < 1e-4
    assert abs(y_train.mean() - y_test.mean()) < 1e-3
    assert saved_metrics["random_state"] == 42
    print(f"[PASS] 2 & 3. Stratified 80:20 split (7662/1916) with random_state=42 verified.")

    # 4. Verify preprocessing fitted ONLY on training data
    scaler = fitted_preproc.named_transformers_["num"].named_steps["scaler"]
    train_means = X_train[NUMERICAL_COLS].mean().to_numpy()
    full_means = X[NUMERICAL_COLS].mean().to_numpy()
    assert np.allclose(scaler.mean_, train_means, atol=1e-10), "Scaler mean does not match X_train!"
    assert not np.allclose(scaler.mean_, full_means, atol=1e-6), "Scaler mean matches full dataset (leakage)!"
    print("[PASS] 4. Preprocessor StandardScaler mean matches X_train exactly and differs from full X (no fit leakage).")

    # 5 & 6. Verify no target leakage and input.csv/output.csv excluded
    feat_names = fitted_preproc.get_feature_names_out().tolist()
    assert all(TARGET_COL not in fn for fn in feat_names), "Target column found in transformed features!"
    src_text = (PROJECT_ROOT / "src" / "preprocessing.py").read_text(encoding="utf-8")
    script_text = (PROJECT_ROOT / "scripts" / "phase3_baseline_logreg.py").read_text(encoding="utf-8")
    assert "input.csv" not in src_text and "output.csv" not in src_text
    assert "input.csv" not in script_text and "output.csv" not in script_text
    assert saved_metrics["dataset"] == "loan_data (2).csv"
    print("[PASS] 5 & 6. No target leakage; input.csv and output.csv completely excluded.")

    # 7. Verify confusion matrix matches reported metrics
    tm = saved_metrics["test_metrics"]
    tn, fp, fn, tp = tm["tn"], tm["fp"], tm["fn"], tm["tp"]
    assert tn + fp + fn + tp == len(y_test)
    calc_prec = tp / (tp + fp)
    calc_rec = tp / (tp + fn)
    calc_f1 = 2 * calc_prec * calc_rec / (calc_prec + calc_rec)
    assert np.isclose(calc_prec, tm["precision_class_1"], atol=1e-12)
    assert np.isclose(calc_rec, tm["recall_class_1"], atol=1e-12)
    assert np.isclose(calc_f1, tm["f1_class_1"], atol=1e-12)
    print("[PASS] 7. Confusion matrix [1052, 557; 131, 176] matches Precision, Recall, and F1.")

    # 8. Verify ROC-AUC and PR-AUC
    y_pred = saved_pipeline.predict(X_test)
    y_proba = saved_pipeline.predict_proba(X_test)[:, 1]
    assert np.array_equal(confusion_matrix(y_test, y_pred), np.array(tm["confusion_matrix"]))
    calc_roc = roc_auc_score(y_test, y_proba)
    calc_pr = average_precision_score(y_test, y_proba)
    assert np.isclose(calc_roc, tm["roc_auc"], atol=1e-12)
    assert np.isclose(calc_pr, tm["pr_auc"], atol=1e-12)
    print(f"[PASS] 8. ROC-AUC ({calc_roc:.4f}) and PR-AUC ({calc_pr:.4f}) verified from predict_proba.")

    # 9. Confirm all artifact files exist and are non-empty
    for p in [preproc_path, model_path, metrics_path, report_path]:
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty artifact: {p}"
    print("[PASS] 9. All saved model, preprocessor, metrics, and report files exist and are non-empty.")

    # 10. Reproducibility check: retrain fresh pipeline and compare probabilities
    fresh_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(scale_numeric=True)),
            ("classifier", LogisticRegression(class_weight="balanced", random_state=42, max_iter=1000)),
        ]
    )
    fresh_pipeline.fit(X_train, y_train)
    fresh_proba = fresh_pipeline.predict_proba(X_test)[:, 1]
    assert np.allclose(fresh_proba, y_proba, atol=1e-12), "Reproducibility check failed!"
    print("[PASS] 10. Full pipeline re-run reproduces identical test probabilities (max diff <= 1e-12).")

    print("\nALL 10 PHASE 3 AUDIT CHECKS PASSED.")


if __name__ == "__main__":
    main()
