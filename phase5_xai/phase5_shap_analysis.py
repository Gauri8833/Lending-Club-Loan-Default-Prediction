"""Phase 5: Explainable AI (XAI) Analysis using SHAP.

Loads the existing saved Phase 3 baseline and Phase 4 tuned Logistic Regression
pipelines without retraining or modifying any previous phase artifacts. Generates
global feature importance, SHAP summary/dependence plots, individual borrower
waterfall explanations (high-risk and low-risk), and a Phase 3 vs Phase 4 comparison.
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import (
    DEFAULT_DATA_PATH,
    TARGET_COL,
    load_main_dataset,
    split_features_target,
    stratified_split,
)

PHASE5_DIR = PROJECT_ROOT / "phase5_xai"
FIGURES_DIR = PHASE5_DIR / "figures"
RANDOM_STATE = 42


def clean_feature_names(raw_names: np.ndarray) -> List[str]:
    """Strip ColumnTransformer prefixes for readable plots."""
    return [str(n).replace("num__", "").replace("cat__", "") for n in raw_names]


def summarize_individual_shap(
    idx: int,
    raw_row: pd.Series,
    y_true: int,
    prob: float,
    shap_vals: np.ndarray,
    base_val: float,
    feat_names: List[str],
    top_k: int = 5,
) -> Dict[str, Any]:
    """Extract top positive (risk-increasing) and negative (risk-decreasing) SHAP drivers."""
    order_pos = np.argsort(shap_vals)[::-1]
    order_neg = np.argsort(shap_vals)
    top_risk_drivers = [
        {"feature": feat_names[i], "shap_value": float(shap_vals[i])}
        for i in order_pos[:top_k]
        if shap_vals[i] > 0
    ]
    top_protective_drivers = [
        {"feature": feat_names[i], "shap_value": float(shap_vals[i])}
        for i in order_neg[:top_k]
        if shap_vals[i] < 0
    ]
    return {
        "test_row_position": int(idx),
        "actual_not_fully_paid": int(y_true),
        "predicted_default_probability": float(prob),
        "base_value_log_odds": float(base_val),
        "predicted_log_odds": float(base_val + np.sum(shap_vals)),
        "raw_features": {k: (float(v) if isinstance(v, (int, float, np.number)) else str(v)) for k, v in raw_row.items()},
        "top_risk_increasing_drivers": top_risk_drivers,
        "top_risk_decreasing_drivers": top_protective_drivers,
    }


def main() -> None:
    PHASE5_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load existing saved models (do NOT retrain)
    p3_pipe = joblib.load(PROJECT_ROOT / "models" / "baseline_logreg_pipeline.joblib")
    p4_pipe = joblib.load(PROJECT_ROOT / "models" / "phase4_best_model_pipeline.joblib")

    # 2. Load main dataset & reproduce exact 80:20 split
    df = load_main_dataset(DEFAULT_DATA_PATH)
    X, y = split_features_target(df, TARGET_COL)
    X_train, X_test, y_train, y_test = stratified_split(X, y, test_size=0.2, random_state=RANDOM_STATE)

    # 3. Transform train & test data using each pipeline's fitted preprocessor
    p3_pre = p3_pipe.named_steps["preprocessor"]
    p3_clf = p3_pipe.named_steps["classifier"]
    p3_names = clean_feature_names(p3_pre.get_feature_names_out())
    X_train_p3 = pd.DataFrame(p3_pre.transform(X_train), columns=p3_names)
    X_test_p3 = pd.DataFrame(p3_pre.transform(X_test), columns=p3_names)

    p4_pre = p4_pipe.named_steps["preprocessor"]
    p4_clf = p4_pipe.named_steps["classifier"]
    p4_names = clean_feature_names(p4_pre.named_steps["col_tx"].get_feature_names_out())
    X_train_p4 = pd.DataFrame(p4_pre.transform(X_train), columns=p4_names)
    X_test_p4 = pd.DataFrame(p4_pre.transform(X_test), columns=p4_names)

    # 4. Compute SHAP values via LinearExplainer (exact for Logistic Regression)
    explainer_p4 = shap.LinearExplainer(p4_clf, X_train_p4)
    shap_exp_p4 = explainer_p4(X_test_p4)
    shap_vals_p4 = shap_exp_p4.values
    base_val_p4 = float(np.atleast_1d(explainer_p4.expected_value)[0])

    explainer_p3 = shap.LinearExplainer(p3_clf, X_train_p3)
    shap_exp_p3 = explainer_p3(X_test_p3)
    shap_vals_p3 = shap_exp_p3.values

    # 5. Global Feature Importance (Mean |SHAP|)
    mean_abs_p4 = np.mean(np.abs(shap_vals_p4), axis=0)
    global_p4_df = (
        pd.DataFrame({"feature": p4_names, "mean_abs_shap": mean_abs_p4})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    mean_abs_p3 = np.mean(np.abs(shap_vals_p3), axis=0)
    global_p3_df = (
        pd.DataFrame({"feature": p3_names, "mean_abs_shap": mean_abs_p3})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    print("=== Phase 4 Top 10 Global SHAP Features (Mean |SHAP|) ===")
    print(global_p4_df.head(10).to_string(index=False))

    # Plot 1: Global Bar Plot (Phase 4)
    plt.figure(figsize=(8, 6))
    shap.plots.bar(shap_exp_p4, max_display=15, show=False)
    plt.title("Phase 4 Tuned Logistic Regression — Global Feature Importance (Mean |SHAP|)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "phase5_global_bar_phase4.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Plot 2: Summary Beeswarm Plot (Phase 4)
    plt.figure(figsize=(9, 6))
    shap.plots.beeswarm(shap_exp_p4, max_display=15, show=False)
    plt.title("Phase 4 Tuned Logistic Regression — SHAP Summary Beeswarm Plot")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "phase5_summary_beeswarm_phase4.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Plot 3, 4, 5: SHAP Dependence Plots
    # Use unscaled original/engineered values on x-axis? Standard scaled values in X_test_p4 show exact SHAP linear relationship
    # Let's plot dependence on X_test_p4 for int.rate, fico, and inq.last.6mths
    for feat, color_feat, fname in [
        ("int.rate", "fico", "phase5_dependence_int_rate.png"),
        ("fico", "int.rate", "phase5_dependence_fico.png"),
        ("inq.last.6mths", "int.rate", "phase5_dependence_inq_last_6mths.png"),
    ]:
        plt.figure(figsize=(7, 5))
        shap.dependence_plot(
            feat,
            shap_vals_p4,
            X_test_p4,
            interaction_index=color_feat,
            show=False,
        )
        plt.title(f"SHAP Dependence Plot: {feat} (colored by {color_feat})")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / fname, dpi=150, bbox_inches="tight")
        plt.close()

    # 6. Individual Borrower Predictions (High Risk vs Low Risk in X_test)
    probs_p4 = p4_pipe.predict_proba(X_test)[:, 1]
    y_test_arr = y_test.to_numpy()

    # Pick highest-probability actual default as High-Risk example, and lowest-probability actual paid as Low-Risk example
    pos_indices = np.where(y_test_arr == 1)[0]
    neg_indices = np.where(y_test_arr == 0)[0]
    high_risk_idx = int(pos_indices[np.argmax(probs_p4[pos_indices])])
    low_risk_idx = int(neg_indices[np.argmin(probs_p4[neg_indices])])

    # Waterfall plot: High Risk
    plt.figure(figsize=(9, 6))
    shap.plots.waterfall(shap_exp_p4[high_risk_idx], max_display=12, show=False)
    plt.title(f"High-Risk Borrower (Test Row #{high_risk_idx}, Prob={probs_p4[high_risk_idx]:.3f})")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "phase5_waterfall_high_risk_borrower.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Waterfall plot: Low Risk
    plt.figure(figsize=(9, 6))
    shap.plots.waterfall(shap_exp_p4[low_risk_idx], max_display=12, show=False)
    plt.title(f"Low-Risk Borrower (Test Row #{low_risk_idx}, Prob={probs_p4[low_risk_idx]:.3f})")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "phase5_waterfall_low_risk_borrower.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 7. Phase 3 vs Phase 4 Global SHAP Comparison Plot
    comp_df = pd.merge(
        global_p4_df.rename(columns={"mean_abs_shap": "phase4_mean_abs_shap"}),
        global_p3_df.rename(columns={"mean_abs_shap": "phase3_mean_abs_shap"}),
        on="feature",
        how="outer",
    ).fillna(0.0)
    comp_top12 = comp_df.sort_values("phase4_mean_abs_shap", ascending=False).head(12).iloc[::-1]

    y_pos = np.arange(len(comp_top12))
    height = 0.38
    plt.figure(figsize=(9, 6))
    plt.barh(y_pos - height / 2, comp_top12["phase3_mean_abs_shap"], height=height, label="Phase 3 Baseline (Raw)", color="#718096")
    plt.barh(y_pos + height / 2, comp_top12["phase4_mean_abs_shap"], height=height, label="Phase 4 Tuned (Engineered)", color="#2b6cb0")
    plt.yticks(y_pos, comp_top12["feature"])
    plt.xlabel("Mean |SHAP Value| (Impact on Log-Odds)")
    plt.title("Phase 3 vs. Phase 4 Global Feature Importance (Mean |SHAP|)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "phase5_phase3_vs_phase4_global_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 8. Save structured JSON metrics
    high_risk_summary = summarize_individual_shap(
        high_risk_idx,
        X_test.iloc[high_risk_idx],
        y_test_arr[high_risk_idx],
        probs_p4[high_risk_idx],
        shap_vals_p4[high_risk_idx],
        base_val_p4,
        p4_names,
    )
    low_risk_summary = summarize_individual_shap(
        low_risk_idx,
        X_test.iloc[low_risk_idx],
        y_test_arr[low_risk_idx],
        probs_p4[low_risk_idx],
        shap_vals_p4[low_risk_idx],
        base_val_p4,
        p4_names,
    )

    metrics_out = {
        "shap_version": shap.__version__,
        "background_rows": int(len(X_train)),
        "explained_test_rows": int(len(X_test)),
        "phase4_base_value_log_odds": base_val_p4,
        "phase4_top_15_global_shap": global_p4_df.head(15).to_dict(orient="records"),
        "phase3_top_15_global_shap": global_p3_df.head(15).to_dict(orient="records"),
        "high_risk_borrower_example": high_risk_summary,
        "low_risk_borrower_example": low_risk_summary,
        "generated_plots": sorted([p.name for p in FIGURES_DIR.glob("*.png")]),
    }

    metrics_path = PHASE5_DIR / "phase5_xai_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_out, f, indent=2)

    print(f"\nHigh-risk borrower test row #{high_risk_idx}: prob={probs_p4[high_risk_idx]:.4f}, actual={y_test_arr[high_risk_idx]}")
    print(f"Low-risk borrower test row  #{low_risk_idx}: prob={probs_p4[low_risk_idx]:.4f}, actual={y_test_arr[low_risk_idx]}")
    print(f"Generated {len(metrics_out['generated_plots'])} SHAP plots in {FIGURES_DIR}")
    print(f"Saved XAI metrics to {metrics_path}")


if __name__ == "__main__":
    main()
