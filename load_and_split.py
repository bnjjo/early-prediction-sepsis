#!/usr/bin/env python3

"""Load the PhysioNet/CinC 2019 sepsis dataset, merge all patients into one
DataFrame, do a patient-level train/test split, print summaries, and save parquet.

Run: `python3 load_and_split.py` or `python load_and_split.py`

OR (linux and macOS only):

sh```
chmod +x load_and_split.py
./load_and_split.py
```

"""

import glob
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from download_dataset import download
from sklearn.model_selection import train_test_split
from tqdm import tqdm

SET_NAMES = {"A": "training_setA", "B": "training_setB"}
OUT_DIR = "processed"
RANDOM_STATE = 42
TEST_SIZE = 0.20


def _list_files():
    """Return list of (filepath, hospital) tuples for every .psv file."""
    files = []
    for hospital, set_name in SET_NAMES.items():
        pattern = os.path.join("data", "**", set_name, "*.psv")
        for fp in sorted(glob.glob(pattern, recursive=True)):
            files.append((fp, hospital))
    return files


def load_one(args):
    """Read a single .psv patient file and annotate it.

    Adds patient_id (filename stem, e.g. p000001), hospital ("A"/"B"), and
    hour (0-based row order within the patient). Returns a float32 DataFrame.
    """
    fp, hospital = args
    patient_id = os.path.splitext(os.path.basename(fp))[0]
    df = pd.read_csv(fp, sep="|")
    df = df.astype(np.float32)
    df.insert(0, "patient_id", patient_id)
    df.insert(1, "hospital", hospital)
    df.insert(2, "hour", np.arange(len(df), dtype=np.int32))
    return df


def main():
    # downloads the dataset if not already present
    files = _list_files()
    if not files:
        download()
        files = _list_files()
    if not files:
        raise SystemExit("No .psv files found under data/")

    print(f"Found {len(files)} .psv files across {len(SET_NAMES)} hospitals.")

    # Read all files in parallel with a progress bar.
    frames = []
    with ProcessPoolExecutor() as ex:
        for df in tqdm(
            ex.map(load_one, files, chunksize=16),
            total=len(files),
            desc="Reading .psv files",
        ):
            frames.append(df)

    print("Concatenating...")
    data = pd.concat(frames, ignore_index=True)
    del frames

    # Downcast the numeric (non-id/hospital/hour) columns to float32.
    num_cols = [
        c for c in data.columns if c not in ("patient_id", "hospital", "hour")
    ]
    data[num_cols] = data[num_cols].astype(np.float32)

    # --- Patient-level train/test split -------------------------------------
    # One row per patient: did this patient EVER become septic? Used to
    # stratify the split so the sepsis prevalence is preserved across sides.
    patient_sepsis = data.groupby("patient_id")["SepsisLabel"].max()
    patient_ids = patient_sepsis.index.to_numpy()
    patient_ever = (patient_sepsis.to_numpy() > 0).astype(int)

    train_ids, test_ids = train_test_split(
        patient_ids,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=patient_ever,
    )
    train_set = set(train_ids)
    test_set = set(test_ids)

    # No patient may appear on both sides.
    assert train_set.isdisjoint(test_set), "Patient overlap between train/test!"

    train = data[data["patient_id"].isin(train_set)].reset_index(drop=True)
    test = data[data["patient_id"].isin(test_set)].reset_index(drop=True)

    # Belt-and-suspenders: verify at the row level too.
    assert set(train["patient_id"]).isdisjoint(set(test["patient_id"])), (
        "Patient overlap detected in materialized frames!"
    )

    # --- Summaries ----------------------------------------------------------
    def summarize(name, df):
        n_rows = len(df)
        n_patients = df["patient_id"].nunique()
        sepsis_patients = int((df.groupby("patient_id")["SepsisLabel"].max() > 0).sum())
        pct_sepsis_patients = 100.0 * sepsis_patients / n_patients
        pct_pos_rows = 100.0 * (df["SepsisLabel"] > 0).sum() / n_rows
        print(f"\n[{name}]")
        print(f"  rows             : {n_rows:,}")
        print(f"  patients         : {n_patients:,}")
        print(
            f"  sepsis patients  : {sepsis_patients:,} "
            f"({pct_sepsis_patients:.2f}%)"
        )
        print(f"  positive rows    : {pct_pos_rows:.2f}%")

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    summarize("ALL", data)
    summarize("TRAIN", train)
    summarize("TEST", test)

    # --- Missingness --------------------------------------------------------
    miss = data[num_cols].isna().mean().mul(100).sort_values(ascending=False)
    print("\nTop 10 most-missing columns:")
    for col, pct in miss.head(10).items():
        print(f"  {col:<20}: {pct:5.2f}%")

    # --- Save ---------------------------------------------------------------
    os.makedirs(OUT_DIR, exist_ok=True)
    data.to_parquet(os.path.join(OUT_DIR, "all.parquet"), index=False)
    train.to_parquet(os.path.join(OUT_DIR, "train.parquet"), index=False)
    test.to_parquet(os.path.join(OUT_DIR, "test.parquet"), index=False)
    print(f"\nSaved all.parquet, train.parquet, test.parquet to {OUT_DIR}/")


if __name__ == "__main__":
    main()
