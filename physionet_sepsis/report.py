import pandas as pd

META_COLS = ("patient_id", "hospital", "hour")


def summarize(name: str, df: pd.DataFrame) -> None:
    """Print row/patient/sepsis counts for one DataFrame."""
    n_rows = len(df)
    n_patients = df["patient_id"].nunique()
    sepsis_patients = int((df.groupby("patient_id")["SepsisLabel"].max() > 0).sum())
    pct_sepsis_patients = 100.0 * sepsis_patients / n_patients
    pct_pos_rows = 100.0 * (df["SepsisLabel"] > 0).sum() / n_rows
    print(f"\n[{name}]")
    print(f"  rows             : {n_rows:,}")
    print(f"  patients         : {n_patients:,}")
    print(f"  sepsis patients  : {sepsis_patients:,} ({pct_sepsis_patients:.2f}%)")
    print(f"  positive rows    : {pct_pos_rows:.2f}%")


def summarize_all(data: pd.DataFrame, train: pd.DataFrame, test: pd.DataFrame) -> None:
    """Print the summary block for the full data, train, and test sets."""
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    summarize("ALL", data)
    summarize("TRAIN", train)
    summarize("TEST", test)


def report_missingness(data: pd.DataFrame, top: int = 10) -> None:
    """Print the most-missing columns."""
    features = data.drop(columns=list(META_COLS))
    miss = features.isna().mean().mul(100).sort_values(ascending=False)
    print(f"\nTop {top} most-missing columns:")
    for col, pct in miss.head(top).items():
        print(f"  {col:<20}: {pct:5.2f}%")
