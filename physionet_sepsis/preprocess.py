import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
TEST_SIZE    = 0.20


def split(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Patient-level train/test split, stratified on 'ever became septic'.

    Returns (train, test). No patient appears on both sides.
    """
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
    assert train_set.isdisjoint(test_set), "Patient overlap between train/test!"

    train = data[data["patient_id"].isin(train_set)].reset_index(drop=True)
    test = data[data["patient_id"].isin(test_set)].reset_index(drop=True)

    assert set(train["patient_id"]).isdisjoint(set(test["patient_id"])), (
        "Patient overlap detected in materialized frames!"
    )
    return train, test
