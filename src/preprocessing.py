"""Modular data loading, splitting, and preprocessing utilities for Lending Club loan default prediction."""

from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DEFAULT_DATA_PATH = Path(r"C:\Lending-Club-Loan-Default-Prediction\Lending_Dataset\loan_data (2).csv")
TARGET_COL = "not.fully.paid"
CATEGORICAL_COLS = ["purpose"]
NUMERICAL_COLS = [
    "credit.policy",
    "int.rate",
    "installment",
    "log.annual.inc",
    "dti",
    "fico",
    "days.with.cr.line",
    "revol.bal",
    "revol.util",
    "inq.last.6mths",
    "delinq.2yrs",
    "pub.rec",
]


def load_main_dataset(data_path: Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load the original loan_data (2).csv dataset without modifying it."""
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at {data_path}")
    return pd.read_csv(data_path)


def split_features_target(
    df: pd.DataFrame,
    target_col: str = TARGET_COL,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Separate input features X and target y, ensuring target is excluded from X."""
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset.")
    X = df.drop(columns=[target_col]).copy()
    y = df[target_col].astype(int).copy()
    assert target_col not in X.columns, "Target leakage detected in X!"
    return X, y


def stratified_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform a stratified train/test split before any preprocessing."""
    return train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )


def build_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    """Build a leakage-free ColumnTransformer for numerical and categorical features.

    Args:
        scale_numeric: Whether to apply StandardScaler to numerical columns.
            True for linear/neural/distance models; False for tree-based models.
    """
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

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERICAL_COLS),
            ("cat", categorical_transformer, CATEGORICAL_COLS),
        ],
        remainder="drop",
    )
