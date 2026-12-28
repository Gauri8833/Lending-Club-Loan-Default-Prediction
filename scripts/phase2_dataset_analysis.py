"""Phase 2: Detailed Dataset Analysis for Lending Club Loan Default Prediction.

Reads the three original CSV files from C:\\Lending-Club-Loan-Default-Prediction\\Lending_Dataset
without modifying them, and prints a structured summary of all diagnostics.
"""

from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR = Path(r"C:\Lending-Club-Loan-Default-Prediction\Lending_Dataset")
MAIN_PATH = DATA_DIR / "loan_data (2).csv"
INPUT_PATH = DATA_DIR / "input.csv"
OUTPUT_PATH = DATA_DIR / "output.csv"


def analyze_outliers_iqr(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Compute IQR bounds, outlier counts, and percentages for numeric columns."""
    rows = []
    n = len(df)
    for col in cols:
        s = df[col]
        q1 = s.quantile(0.25)
        q3 = s.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outlier_mask = (s < lower) | (s > upper)
        count = int(outlier_mask.sum())
        rows.append(
            {
                "column": col,
                "min": float(s.min()),
                "q1": float(q1),
                "median": float(s.median()),
                "mean": float(s.mean()),
                "q3": float(q3),
                "max": float(s.max()),
                "skew": float(s.skew()),
                "iqr_lower": float(lower),
                "iqr_upper": float(upper),
                "outliers": count,
                "outlier_pct": round(100.0 * count / n, 2),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    df_main = pd.read_csv(MAIN_PATH)
    df_in = pd.read_csv(INPUT_PATH, header=None)
    df_out = pd.read_csv(OUTPUT_PATH, header=None)

    print("=== 1. EXACT SHAPES ===")
    print(f"loan_data (2).csv (header=0): {df_main.shape}")
    print(f"input.csv (header=None):      {df_in.shape}  (note: header=0 would be ({df_in.shape[0]-1}, {df_in.shape[1]}))")
    print(f"output.csv (header=None):     {df_out.shape}  (note: header=0 would be ({df_out.shape[0]-1}, {df_out.shape[1]}))")

    print("\n=== 2. ORIGINAL COLUMNS (loan_data (2).csv) ===")
    for i, c in enumerate(df_main.columns, 1):
        print(f"{i:2d}. {c} ({df_main[c].dtype})")

    print("\n=== 3. TARGET VARIABLE: not.fully.paid ===")
    vc = df_main["not.fully.paid"].value_counts().sort_index()
    for cls, cnt in vc.items():
        pct = 100.0 * cnt / len(df_main)
        print(f"Class {cls}: {cnt} rows ({pct:.2f}%)")

    print("\n=== 4. MISSING VALUES ===")
    for name, df in [("loan_data (2).csv", df_main), ("input.csv", df_in), ("output.csv", df_out)]:
        total_missing = int(df.isna().sum().sum())
        print(f"{name}: total missing = {total_missing} ({100.0 * total_missing / df.size:.4f}%)")

    print("\n=== 5. DUPLICATE RECORDS ===")
    print(f"loan_data (2).csv exact duplicate rows: {int(df_main.duplicated().sum())}")
    feat_cols = [c for c in df_main.columns if c != "not.fully.paid"]
    print(f"loan_data (2).csv duplicate feature rows (excl. target): {int(df_main.duplicated(subset=feat_cols).sum())}")
    print(f"input.csv exact duplicate rows:  {int(df_in.duplicated().sum())}")
    print(f"output.csv exact duplicate rows: {int(df_out.duplicated().sum())} (expected, binary pairs)")

    print("\n=== 6. CATEGORICAL VS NUMERICAL COLUMNS ===")
    cat_cols = df_main.select_dtypes(include=["object", "category"]).columns.tolist()
    num_cols = df_main.select_dtypes(include=[np.number]).columns.tolist()
    print(f"Categorical ({len(cat_cols)}): {cat_cols}")
    print(f"Numerical ({len(num_cols)}): {num_cols}")
    print("\nPurpose value counts:")
    for val, cnt in df_main["purpose"].value_counts().items():
        print(f"  {val:20s}: {cnt:4d} ({100.0 * cnt / len(df_main):.2f}%)")

    print("\n=== 7. OUTLIER & DISTRIBUTION ANALYSIS (NUMERICAL FEATURES) ===")
    num_features = [c for c in num_cols if c != "not.fully.paid"]
    outlier_df = analyze_outliers_iqr(df_main, num_features)
    print(outlier_df.to_string(index=False))

    print("\n=== 8. ROW-BY-ROW CORRESPONDENCE CHECK ===")
    # Check output.csv vs not.fully.paid
    same_len = len(df_main) == len(df_in) == len(df_out)
    print(f"Row counts match (9578): {same_len}")

    out_col0_eq = bool((df_out[0] == df_main["not.fully.paid"]).all())
    out_col1_eq = bool((df_out[1] == (1 - df_main["not.fully.paid"])).all())
    print(f"output.csv col 0 == not.fully.paid:     {out_col0_eq}")
    print(f"output.csv col 1 == 1 - not.fully.paid: {out_col1_eq}")

    # Check input.csv numeric columns vs loan_data (2).csv
    # Based on inspection: col 0=credit.policy, cols 1..8=int.rate..revol.util, cols 9..11=inq..pub.rec? Or purpose one-hot?
    # Let's check exact column-by-column numeric match against loan_data (2).csv
    numeric_no_target = [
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
    matched_cols = []
    for j in range(df_in.shape[1]):
        for col in numeric_no_target:
            if np.allclose(df_in[j].to_numpy(dtype=float), df_main[col].to_numpy(dtype=float), atol=1e-6):
                matched_cols.append((j, col))
                break
    print(f"input.csv columns matching loan_data (2).csv numeric features ({len(matched_cols)}/{len(numeric_no_target)}):")
    for j, col in matched_cols:
        print(f"  input col {j:2d} == {col}")

    # Check remaining columns in input.csv against one-hot encoded purpose
    matched_indices = {j for j, _ in matched_cols}
    rem_indices = [j for j in range(df_in.shape[1]) if j not in matched_indices]
    dummies = pd.get_dummies(df_main["purpose"], dtype=int)
    purpose_matches = []
    for j in rem_indices:
        for pcol in dummies.columns:
            if np.array_equal(df_in[j].to_numpy(dtype=int), dummies[pcol].to_numpy(dtype=int)):
                purpose_matches.append((j, pcol))
                break
    print(f"input.csv remaining columns matching one-hot 'purpose' ({len(purpose_matches)}/{len(rem_indices)}):")
    for j, pcol in purpose_matches:
        print(f"  input col {j:2d} == purpose:{pcol}")

    col12_is_target = bool((df_in[12] == df_main["not.fully.paid"]).all())
    out0_is_small_biz = bool((df_out[0] == (df_main["purpose"] == "small_business").astype(int)).all())
    out1_is_complement = bool((df_out[1] == 1 - df_out[0]).all())
    print("\nCRITICAL SCHEMA MISMATCH / LEAKAGE CHECK:")
    print(f"  input.csv col 12 == not.fully.paid (TARGET LEAKED INTO INPUT): {col12_is_target}")
    print(f"  output.csv col 0 == (purpose == 'small_business'):             {out0_is_small_biz}")
    print(f"  output.csv col 1 == 1 - output.csv col 0:                      {out1_is_complement}")

    print("\n=== 9. FEATURE CORRELATION WITH TARGET ===")
    corr = df_main[num_cols].corr()["not.fully.paid"].drop("not.fully.paid").sort_values()
    for col, val in corr.items():
        print(f"  {col:20s}: {val:+.4f}")


if __name__ == "__main__":
    main()
