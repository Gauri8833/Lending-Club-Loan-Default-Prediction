"""Final Model Selection Diagnostics (CV-only on X_train; zero test-set tuning).

Checks how feature engineering, regularization (C), and class imbalance weighting
affect 5-fold Stratified CV performance on X_train, and summarizes all Phase 3 & 4
models for final model selection.
"""

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import build_phase4_preprocessor
from src.preprocessing import (
    DEFAULT_DATA_PATH,
    TARGET_COL,
    load_main_dataset,
    split_features_target,
    stratified_split,
)


def main() -> None:
    df = load_main_dataset(DEFAULT_DATA_PATH)
    X, y = split_features_target(df, TARGET_COL)
    X_train, X_test, y_train, y_test = stratified_split(X, y, test_size=0.2, random_state=42)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
    }

    configs = [
        ("Raw + balanced + C=1.0 (Phase 3)", False, "balanced", 1.0),
        ("Eng + balanced + C=1.0", True, "balanced", 1.0),
        ("Eng + balanced + C=5.0 (Phase 4)", True, "balanced", 5.0),
        ("Eng + balanced + C=0.1 (Stronger Reg)", True, "balanced", 0.1),
        ("Raw + balanced + C=0.1 (Stronger Reg)", False, "balanced", 0.1),
        ("Eng + unweighted + C=1.0", True, None, 1.0),
    ]

    print("=== 5-FOLD STRATIFIED CV ABLATION ON X_TRAIN ONLY (7,662 ROWS) ===")
    for label, use_eng, cw, c_val in configs:
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_phase4_preprocessor(use_engineered_features=use_eng, scale_numeric=True)),
                (
                    "classifier",
                    LogisticRegression(
                        class_weight=cw,
                        C=c_val,
                        solver="liblinear",
                        random_state=42,
                        max_iter=2000,
                    ),
                ),
            ]
        )
        res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        print(
            f"{label:40s} | "
            f"ROC-AUC={np.mean(res['test_roc_auc']):.4f} | "
            f"PR-AUC={np.mean(res['test_pr_auc']):.4f} | "
            f"P={np.mean(res['test_precision']):.4f} | "
            f"R={np.mean(res['test_recall']):.4f} | "
            f"F1={np.mean(res['test_f1']):.4f}"
        )


if __name__ == "__main__":
    main()
