"""Clean control for ML-B2: uses GroupKFold for grouped patient_id data."""


def split_cohort(df, GroupKFold):
    gkf = GroupKFold(n_splits=5)
    return list(gkf.split(df, groups=df["patient_id"]))
