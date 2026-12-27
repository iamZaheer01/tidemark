"""Turn a table of exams into pairs of scans from the same patient."""

import numpy as np
import pandas as pd

REQUIRED = ("patient_id", "time")


def make_pairs(exams, how="first", carry=("ef_pred", "ef_true", "scanner")):
    """Pair up exams within each patient, earlier scan first.

    how="first"        every later exam against the patient's first one, which is
                       how cardio-oncology compares a scan with the baseline
    how="consecutive"  each exam against the one just before it

    Columns named in `carry` appear as <name>_before and <name>_after. Changes in
    EF are always after minus before, so a fall is negative.
    """
    missing = [c for c in REQUIRED if c not in exams]
    if missing:
        raise ValueError(f"exams is missing columns: {missing}")
    if exams[list(REQUIRED)].isna().any().any():
        raise ValueError("patient_id and time must not be empty")
    if exams.duplicated(list(REQUIRED)).any():
        raise ValueError("a patient has two exams at the same time; combine them first")
    if how not in ("first", "consecutive"):
        raise ValueError(f"how must be 'first' or 'consecutive', got {how!r}")

    carry = [c for c in carry if c in exams]
    exams = exams.sort_values(list(REQUIRED), kind="stable").reset_index(drop=True)
    grouped = exams.groupby("patient_id", sort=False)
    columns = ["time", *carry]
    before = grouped[columns].shift(1) if how == "consecutive" else exams.loc[_first_row(grouped), columns]
    later = grouped.cumcount().to_numpy() > 0

    pairs = pd.concat(
        [
            exams.loc[later, ["patient_id"]].reset_index(drop=True),
            before.reset_index(drop=True).loc[later].reset_index(drop=True).add_suffix("_before"),
            exams.loc[later, columns].reset_index(drop=True).add_suffix("_after"),
        ],
        axis=1,
    )
    for name in ("ef_pred", "ef_true"):
        if name in carry:
            pairs[f"{name}_change"] = pairs[f"{name}_after"] - pairs[f"{name}_before"]
    if "scanner" in carry:
        known = pairs["scanner_before"].notna() & pairs["scanner_after"].notna()
        same = pairs["scanner_before"] == pairs["scanner_after"]
        pairs["scanner_group"] = np.select([~known, same], ["unknown", "same scanner"], "new scanner")
    return pairs


def _first_row(grouped):
    index = grouped.obj.index.to_series()
    return index.groupby(grouped.ngroup()).transform("first").to_numpy()


def one_per_patient(pairs, seed=0):
    """Keep one random pair per patient, so that every row is a different person."""
    shuffled = pairs.sample(frac=1, random_state=seed)
    return shuffled.drop_duplicates("patient_id").sort_index().reset_index(drop=True)


def split_patients(patient_ids, test_fraction=0.5, seed=0):
    """Boolean mask of test rows. All rows of a patient land on the same side."""
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1")
    ids = pd.Series(patient_ids)
    unique = np.random.default_rng(seed).permutation(ids.unique())
    return ids.isin(unique[: round(len(unique) * test_fraction)]).to_numpy()
