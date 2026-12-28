"""Phase 4: Model Comparison, Feature Engineering, Hyperparameter Tuning & Threshold Optimization.

Preserves all Phase 1-3 artifacts, uses only loan_data (2).csv, performs all CV,
feature selection, hyperparameter tuning, and threshold optimization strictly on
the 80% training split, and evaluates once on the 20% holdout test set.
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import build_phase4_preprocessor
from src.preprocessing import (
    TARGET_COL,
    load_main_dataset,
    split_features_target,
    stratified_split,
)

MODELS_DIR = PROJECT_ROOT / "models"
METRICS_DIR = PROJECT_ROOT / "metrics"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
RANDOM_STATE = 42


def evaluate_predictions(y_true: np.ndarray, y_proba: np.ndarray, threshold: float = 0.5) -> Dict[str, Any]:
    """Compute confusion matrix and imbalance-aware classification metrics."""
    y_pred = (y_proba >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    return {
        "threshold": float(threshold),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "precision_class_1": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_class_1": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_class_1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "confusion_matrix": cm.tolist(),
        "tn": int(cm[0, 0]),
        "fp": int(cm[0, 1]),
        "fn": int(cm[1, 0]),
        "tp": int(cm[1, 1]),
    }


def build_base_models(scale_pos_weight: float) -> Dict[str, Tuple[bool, Any]]:
    """Return dict of model_name -> (scale_numeric, estimator)."""
    return {
        "LogisticRegression": (
            True,
            LogisticRegression(class_weight="balanced", random_state=RANDOM_STATE, max_iter=1500),
        ),
        "RandomForest": (
            False,
            RandomForestClassifier(
                n_estimators=200,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
        "XGBoost": (
            False,
            XGBClassifier(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=4,
                scale_pos_weight=scale_pos_weight,
                eval_metric="logloss",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
    }


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load & split identically to Phase 3 (80:20 stratified, random_state=42)
    df = load_main_dataset()
    X, y = split_features_target(df, TARGET_COL)
    X_train, X_test, y_train, y_test = stratified_split(X, y, test_size=0.2, random_state=RANDOM_STATE)

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = neg_count / pos_count
    print(f"Train rows: {len(X_train)} | Positives: {pos_count} | scale_pos_weight: {scale_pos_weight:.4f}")
    print("Note: LightGBM is not installed in this environment; comparing LogisticRegression, RandomForest, and XGBoost.")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
    }

    # 2. Stage 1: Baseline CV Comparison (Raw vs Engineered Features)
    print("\n=== STAGE 1: 5-Fold Stratified CV Comparison (Raw vs Engineered Features) ===")
    stage1_results = {}
    for feat_mode, use_eng in [("raw_features", False), ("engineered_features", True)]:
        stage1_results[feat_mode] = {}
        for name, (scale_num, est) in build_base_models(scale_pos_weight).items():
            pipe = Pipeline(
                steps=[
                    ("preprocessor", build_phase4_preprocessor(use_engineered_features=use_eng, scale_numeric=scale_num)),
                    ("classifier", est),
                ]
            )
            res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
            summary = {
                m: {"mean": float(np.mean(res[f"test_{m}"])), "std": float(np.std(res[f"test_{m}"]))}
                for m in scoring
            }
            stage1_results[feat_mode][name] = summary
            print(
                f"  [{feat_mode:19s}] {name:18s} | "
                f"ROC-AUC: {summary['roc_auc']['mean']:.4f} | "
                f"PR-AUC: {summary['pr_auc']['mean']:.4f} | "
                f"F1: {summary['f1']['mean']:.4f}"
            )

    # 3. Stage 2: Hyperparameter Tuning without Data Leakage (RandomizedSearchCV on X_train)
    print("\n=== STAGE 2: Hyperparameter Tuning (5-Fold Stratified CV on X_train) ===")
    param_grids = {
        "LogisticRegression": (
            True,
            LogisticRegression(class_weight="balanced", random_state=RANDOM_STATE, max_iter=2000),
            {
                "preprocessor__feature_engineer": ["passthrough", build_phase4_preprocessor(True, True).named_steps["feature_engineer"]],
                "classifier__C": [0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0],
                "classifier__solver": ["lbfgs", "liblinear"],
            },
        ),
        "RandomForest": (
            False,
            RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
            {
                "classifier__n_estimators": [200, 350, 500],
                "classifier__max_depth": [6, 8, 10, 12, None],
                "classifier__min_samples_split": [2, 5, 10, 20],
                "classifier__min_samples_leaf": [2, 4, 8, 12],
                "classifier__max_features": ["sqrt", "log2", 0.4],
            },
        ),
        "XGBoost": (
            False,
            XGBClassifier(
                scale_pos_weight=scale_pos_weight,
                eval_metric="logloss",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            {
                "classifier__n_estimators": [150, 250, 400],
                "classifier__max_depth": [2, 3, 4, 5],
                "classifier__learning_rate": [0.01, 0.03, 0.05, 0.08],
                "classifier__subsample": [0.7, 0.85, 1.0],
                "classifier__colsample_bytree": [0.7, 0.85, 1.0],
                "classifier__min_child_weight": [1, 3, 5, 10],
                "classifier__reg_lambda": [1.0, 5.0, 10.0],
            },
        ),
    }

    tuned_models: Dict[str, Pipeline] = {}
    tuning_summary: Dict[str, Any] = {}

    for name, (scale_num, est, grid) in param_grids.items():
        # For LogisticRegression, test both raw and engineered; for tree models, use engineered features
        if name == "LogisticRegression":
            preproc = build_phase4_preprocessor(use_engineered_features=True, scale_numeric=scale_num)
            # Keep grid simple on engineered features
            search_grid = {k: v for k, v in grid.items() if k != "preprocessor__feature_engineer"}
            n_iter = 16
        else:
            preproc = build_phase4_preprocessor(use_engineered_features=True, scale_numeric=scale_num)
            search_grid = grid
            n_iter = 20

        pipe = Pipeline(steps=[("preprocessor", preproc), ("classifier", est)])
        search = RandomizedSearchCV(
            estimator=pipe,
            param_distributions=search_grid,
            n_iter=n_iter,
            scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision"},
            refit="roc_auc",
            cv=cv,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=0,
        )
        search.fit(X_train, y_train)
        best_idx = search.best_index_
        cv_roc = float(search.cv_results_["mean_test_roc_auc"][best_idx])
        cv_pr = float(search.cv_results_["mean_test_pr_auc"][best_idx])
        tuned_models[name] = search.best_estimator_
        tuning_summary[name] = {
            "best_cv_roc_auc": cv_roc,
            "best_cv_pr_auc": cv_pr,
            "best_params": search.best_params_,
        }
        print(f"  {name:18s} | Best CV ROC-AUC: {cv_roc:.4f} | CV PR-AUC: {cv_pr:.4f}")
        print(f"    Params: {search.best_params_}")

    # Select best model strictly by CV ROC-AUC
    best_model_name = max(tuning_summary, key=lambda k: tuning_summary[k]["best_cv_roc_auc"])
    best_pipeline = tuned_models[best_model_name]
    print(f"\nSelected Best Model (by Train CV ROC-AUC): {best_model_name}")

    # 4. Stage 3: Threshold Optimization on OOF Train Probabilities (No Test Leakage)
    print("\n=== STAGE 3: Threshold Optimization (OOF Train Predictions) ===")
    oof_proba = cross_val_predict(
        best_pipeline, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]
    thresholds = np.arange(0.10, 0.901, 0.01)
    oof_precisions, oof_recalls, oof_f1s = [], [], []
    for th in thresholds:
        preds = (oof_proba >= th).astype(int)
        oof_precisions.append(precision_score(y_train, preds, pos_label=1, zero_division=0))
        oof_recalls.append(recall_score(y_train, preds, pos_label=1, zero_division=0))
        oof_f1s.append(f1_score(y_train, preds, pos_label=1, zero_division=0))

    best_th_idx = int(np.argmax(oof_f1s))
    optimal_threshold = float(round(thresholds[best_th_idx], 2))
    print(
        f"  Optimal Threshold (max OOF F1): {optimal_threshold:.2f} | "
        f"OOF F1={oof_f1s[best_th_idx]:.4f}, P={oof_precisions[best_th_idx]:.4f}, R={oof_recalls[best_th_idx]:.4f}"
    )

    # 5. Stage 4: Final Holdout Test Set Evaluation
    print("\n=== STAGE 4: Holdout Test Set Evaluation (1,916 rows) ===")
    test_results: Dict[str, Any] = {}
    test_probas: Dict[str, np.ndarray] = {}
    for name, pipe in tuned_models.items():
        proba = pipe.predict_proba(X_test)[:, 1]
        test_probas[name] = proba
        res_default = evaluate_predictions(y_test.to_numpy(), proba, threshold=0.50)
        test_results[f"{name}_default_0.50"] = res_default
        print(
            f"  {name:18s} (th=0.50) | ROC-AUC={res_default['roc_auc']:.4f} | "
            f"PR-AUC={res_default['pr_auc']:.4f} | P={res_default['precision_class_1']:.4f} | "
            f"R={res_default['recall_class_1']:.4f} | F1={res_default['f1_class_1']:.4f}"
        )

    best_opt_res = evaluate_predictions(y_test.to_numpy(), test_probas[best_model_name], threshold=optimal_threshold)
    test_results[f"{best_model_name}_optimized_{optimal_threshold:.2f}"] = best_opt_res
    print(
        f"  {best_model_name:18s} (th={optimal_threshold:.2f}) | ROC-AUC={best_opt_res['roc_auc']:.4f} | "
        f"PR-AUC={best_opt_res['pr_auc']:.4f} | P={best_opt_res['precision_class_1']:.4f} | "
        f"R={best_opt_res['recall_class_1']:.4f} | F1={best_opt_res['f1_class_1']:.4f}"
    )
    print("  Best Model Optimized Confusion Matrix:", best_opt_res["confusion_matrix"])

    # 6. Stage 5: Feature Importance Analysis
    col_tx = best_pipeline.named_steps["preprocessor"].named_steps["col_tx"]
    feat_names = [fn.replace("num__", "").replace("cat__", "") for fn in col_tx.get_feature_names_out()]
    clf_step = best_pipeline.named_steps["classifier"]
    if hasattr(clf_step, "feature_importances_"):
        importances = clf_step.feature_importances_
    elif hasattr(clf_step, "coef_"):
        importances = np.abs(clf_step.coef_[0])
    else:
        importances = np.zeros(len(feat_names))

    fi_df = (
        pd.DataFrame({"feature": feat_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    print("\n=== STAGE 5: Top 10 Most Important Features ===")
    print(fi_df.head(10).to_string(index=False))

    # 7. Stage 6: Generate Plots & Save Artifacts
    # Plot 1: ROC Curves
    plt.figure(figsize=(7, 5))
    for name, proba in test_probas.items():
        fpr, tpr, _ = roc_curve(y_test, proba)
        auc_val = roc_auc_score(y_test, proba)
        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc_val:.4f})", linewidth=2)
    plt.plot([0, 1], [0, 1], "k--", alpha=0.6, label="Random (AUC = 0.5000)")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Phase 4 Holdout Test ROC Curves")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "phase4_roc_curves.png", dpi=150)
    plt.close()

    # Plot 2: Precision-Recall Curves
    plt.figure(figsize=(7, 5))
    for name, proba in test_probas.items():
        prec, rec, _ = precision_recall_curve(y_test, proba)
        ap_val = average_precision_score(y_test, proba)
        plt.plot(rec, prec, label=f"{name} (PR-AUC = {ap_val:.4f})", linewidth=2)
    plt.axhline(y_test.mean(), color="k", linestyle="--", alpha=0.6, label=f"Baseline ({y_test.mean():.4f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Phase 4 Holdout Test Precision-Recall Curves")
    plt.legend(loc="upper right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "phase4_pr_curves.png", dpi=150)
    plt.close()

    # Plot 3: Threshold Tuning Curve (OOF)
    plt.figure(figsize=(7, 5))
    plt.plot(thresholds, oof_precisions, label="Precision (Class 1)", linewidth=2)
    plt.plot(thresholds, oof_recalls, label="Recall (Class 1)", linewidth=2)
    plt.plot(thresholds, oof_f1s, label="F1-Score (Class 1)", linewidth=2)
    plt.axvline(optimal_threshold, color="red", linestyle="--", label=f"Optimal Threshold = {optimal_threshold:.2f}")
    plt.xlabel("Classification Threshold")
    plt.ylabel("Score")
    plt.title(f"OOF Threshold Optimization ({best_model_name})")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "phase4_threshold_tuning.png", dpi=150)
    plt.close()

    # Plot 4: Feature Importance (Top 15)
    top15 = fi_df.head(15).iloc[::-1]
    plt.figure(figsize=(8, 6))
    plt.barh(top15["feature"], top15["importance"], color="#2b6cb0")
    plt.xlabel("Importance")
    plt.title(f"Top 15 Features ({best_model_name})")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "phase4_feature_importance.png", dpi=150)
    plt.close()

    # Plot 5: Confusion Matrix (Default vs Optimized)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, (title, res) in zip(
        axes,
        [
            (f"{best_model_name} (th=0.50)", test_results[f"{best_model_name}_default_0.50"]),
            (f"{best_model_name} (th={optimal_threshold:.2f})", best_opt_res),
        ],
    ):
        cm_arr = np.array(res["confusion_matrix"])
        im = ax.imshow(cm_arr, cmap="Blues")
        ax.set_title(title)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred 0", "Pred 1"])
        ax.set_yticklabels(["Actual 0", "Actual 1"])
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm_arr[i, j]), ha="center", va="center", color="black", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "phase4_confusion_matrix_best.png", dpi=150)
    plt.close()

    # Save best model & metrics
    best_model_path = MODELS_DIR / "phase4_best_model_pipeline.joblib"
    joblib.dump(best_pipeline, best_model_path)

    metrics_payload = {
        "best_model_name": best_model_name,
        "optimal_threshold_oof_f1": optimal_threshold,
        "lightgbm_installed": False,
        "stage1_cv_comparison": stage1_results,
        "stage2_tuning_cv": tuning_summary,
        "stage4_test_results": test_results,
        "top_15_features": fi_df.head(15).to_dict(orient="records"),
        "artifacts": {
            "best_model": str(best_model_path.relative_to(PROJECT_ROOT)),
            "figures_dir": str(FIGURES_DIR.relative_to(PROJECT_ROOT)),
        },
    }
    metrics_path = METRICS_DIR / "phase4_model_comparison_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print(f"\nSaved best model to: {best_model_path}")
    print(f"Saved metrics to:    {metrics_path}")
    print(f"Saved 5 plots to:    {FIGURES_DIR}")


if __name__ == "__main__":
    main()
