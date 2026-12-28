"""Domain-specific feature engineering and Phase 4 preprocessing utilities.

All engineered features are computed row-wise from origination-time columns in
loan_data (2).csv, preventing any target or cross-row data leakage.
"""

from typing import List

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.preprocessing import CATEGORICAL_COLS, NUMERICAL_COLS

ENGINEERED_NUMERICAL_COLS: List[str] = [
    "annual_inc",
    "installment_to_income",
    "revol_bal_to_income",
    "log_revol_bal",
    "log_inq_last_6mths",
    "credit_line_years",
    "inq_per_year_cr",
    "fico_x_int_rate",
    "has_derogatory",
]


class LendingFeatureEngineer(BaseEstimator, TransformerMixin):
    """Add domain-specific financial & credit risk features from origination data."""

    def fit(self, X: pd.DataFrame, y=None):  # noqa: D401
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        annual_inc = np.exp(df["log.annual.inc"].astype(float))
        monthly_inc = annual_inc / 12.0
        credit_line_years = df["days.with.cr.line"].astype(float) / 365.25

        df["annual_inc"] = annual_inc
        df["installment_to_income"] = df["installment"].astype(float) / (monthly_inc + 1e-6)
        df["revol_bal_to_income"] = df["revol.bal"].astype(float) / (annual_inc + 1e-6)
        df["log_revol_bal"] = np.log1p(np.maximum(df["revol.bal"].astype(float), 0.0))
        df["log_inq_last_6mths"] = np.log1p(np.maximum(df["inq.last.6mths"].astype(float), 0.0))
        df["credit_line_years"] = credit_line_years
        df["inq_per_year_cr"] = df["inq.last.6mths"].astype(float) / (credit_line_years + 0.5)
        df["fico_x_int_rate"] = df["fico"].astype(float) * df["int.rate"].astype(float)
        df["has_derogatory"] = (
            (df["delinq.2yrs"].astype(float) > 0) | (df["pub.rec"].astype(float) > 0)
        ).astype(int)
        return df


def build_phase4_preprocessor(
    use_engineered_features: bool = True,
    scale_numeric: bool = True,
) -> Pipeline:
    """Build a leakage-free preprocessing pipeline with optional engineered features."""
    num_cols = NUMERICAL_COLS + (ENGINEERED_NUMERICAL_COLS if use_engineered_features else [])

    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    numeric_transformer = Pipeline(steps=num_steps)

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    col_tx = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_cols),
            ("cat", categorical_transformer, CATEGORICAL_COLS),
        ],
        remainder="drop",
    )

    if use_engineered_features:
        return Pipeline(steps=[("feature_engineer", LendingFeatureEngineer()), ("col_tx", col_tx)])
    return Pipeline(steps=[("col_tx", col_tx)])
