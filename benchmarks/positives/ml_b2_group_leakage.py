"""Positive case for ML-B2: random train_test_split on grouped patient_id data."""


def split_cohort(df, train_test_split):
    # Each patient_id has multiple scans; random split leaks patients across train/val.
    _ = df["patient_id"]
    return train_test_split(df, test_size=0.2, random_state=0)
