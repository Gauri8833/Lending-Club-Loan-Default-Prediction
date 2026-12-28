"""Phase 3: Preprocessing Pipeline & Logistic Regression Baseline Model.

Uses only loan_data (2).csv as the single source of truth, performs stratified 80:20
splitting before fitting any transformations, evaluates with Stratified 5-Fold CV on
the training set and holdout evaluation on the test set, and saves artifacts.
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import (
    TARGET_COL,
    build_preprocessor,
    load_main_dataset,
    split_features_target,
    stratified_split,
)

MODELS_DIR = PROJECT_ROOT / "models"
METRICS_DIR = PROJECT_ROOT / "metrics"
RANDOM_STATE = 42


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load original dataset and separate X, y
    df = load_main_dataset()
    X, y = split_features_target(df, target_col=TARGET_COL)

    # 2. Stratified 80:20 split BEFORE any preprocessing
    X_train, X_test, y_train, y_test = stratified_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    print(f"Dataset shape: {df.shape}")
    print(f"Train shape:   {X_train.shape} | Class 1 rate: {y_train.mean():.4f} ({int(y_train.sum())}/{len(y_train)})")
    print(f"Test shape:    {X_test.shape} | Class 1 rate: {y_test.mean():.4f} ({int(y_test.sum())}/{len(y_test)})")

    # 3. Build leakage-free pipeline
    preprocessor = build_preprocessor(scale_numeric=True)
    clf = LogisticRegression(
        class_weight="balanced",
        random_state=RANDOM_STATE,
        max_iter=1000,
    )
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", clf),
        ]
    )

    # 4. Stratified 5-Fold CV on training set only
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_results = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring={
            "roc_auc": "roc_auc",
            "pr_auc": "average_precision",
            "precision": "precision",
            "recall": "recall",
            "f1": "f1",
        },
        n_jobs=-1,
    )

    print("\n=== Training 5-Fold Stratified CV (No Test Data Used) ===")
    cv_summary = {}
    for metric in ["roc_auc", "pr_auc", "precision", "recall", "f1"]:
        vals = cv_results[f"test_{metric}"]
        cv_summary[metric] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
        print(f"  {metric:10s}: {np.mean(vals):.4f} +/- {np.std(vals):.4f}")

    # 5. Fit final baseline pipeline on full X_train
    pipeline.fit(X_train, y_train)
    fitted_preprocessor = pipeline.named_steps["preprocessor"]
    feature_names = fitted_preprocessor.get_feature_names_out().tolist()

    # Save preprocessing pipeline and full model pipeline
    preproc_path = MODELS_DIR / "preprocessor.joblib"
    model_path = MODELS_DIR / "baseline_logreg_pipeline.joblib"
    joblib.dump(fitted_preprocessor, preproc_path)
    joblib.dump(pipeline, model_path)

    # 6. Evaluate once on holdout test set
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    cm = confusion_matrix(y_test, y_pred)
    precision_c1 = float(precision_score(y_test, y_pred, pos_label=1))
    recall_c1 = float(recall_score(y_test, y_pred, pos_label=1))
    f1_c1 = float(f1_score(y_test, y_pred, pos_label=1))
    roc_auc = float(roc_auc_score(y_test, y_proba))
    pr_auc = float(average_precision_score(y_test, y_proba))

    print("\n=== Holdout Test Set Evaluation (20% = 1,916 rows) ===")
    print("Confusion Matrix (rows=actual [0,1], cols=pred [0,1]):")
    print(cm)
    print(f"Precision (Class 1): {precision_c1:.4f}")
    print(f"Recall    (Class 1): {recall_c1:.4f}")
    print(f"F1-Score  (Class 1): {f1_c1:.4f}")
    print(f"ROC-AUC:             {roc_auc:.4f}")
    print(f"PR-AUC:              {pr_auc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, digits=4))

    metrics_payload = {
        "model": "LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)",
        "dataset": "loan_data (2).csv",
        "random_state": RANDOM_STATE,
        "split": {
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "train_positive_rate": float(y_train.mean()),
            "test_positive_rate": float(y_test.mean()),
        },
        "num_transformed_features": len(feature_names),
        "transformed_feature_names": feature_names,
        "cv_5fold_train": cv_summary,
        "test_metrics": {
            "confusion_matrix": cm.tolist(),
            "tn": int(cm[0, 0]),
            "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]),
            "tp": int(cm[1, 1]),
            "precision_class_1": precision_c1,
            "recall_class_1": recall_c1,
            "f1_class_1": f1_c1,
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
        },
        "artifacts": {
            "preprocessor": str(preproc_path.relative_to(PROJECT_ROOT)),
            "pipeline": str(model_path.relative_to(PROJECT_ROOT)),
        },
    }

    metrics_path = METRICS_DIR / "phase3_baseline_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print(f"\nSaved preprocessor to: {preproc_path}")
    print(f"Saved model pipeline to: {model_path}")
    print(f"Saved metrics to: {metrics_path}")


if __name__ == "__main__":
    main()
