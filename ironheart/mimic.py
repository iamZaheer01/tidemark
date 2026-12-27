"""Read EF labels from the MIMIC-IV-Echo tables, without touching any video.

Written from the public documentation of MIMIC-IV-Echo v1.0.1 and tested on
made-up rows in that format. It has NOT yet been run on the real files, which
need credentialed access.

Two CSVs are enough to learn whether the project is feasible:

    python -m ironheart.mimic path/to/structured_measurement.csv path/to/echo-study-list.csv

Only totals are printed, never a patient's row.
"""

import argparse

import numpy as np
import pandas as pd

# Best method first. Mixing methods between two visits can create a fake change,
# so the method is kept next to every value.
METHODS = ("biplane_lvef", "lvef_3d", "lvef")
MEASURES = (*METHODS, "lvef_upper")
PLAUSIBLE = (5, 90)


def read_ef(path, chunksize=1_000_000):
    """One EF per transthoracic study: columns measurement_id, ef_true, method.

    `lvef` with a different `lvef_upper` is read as a range and replaced by its
    midpoint. That is our interpretation of the documentation; check it on the
    real file.
    """
    kept, types = [], set()
    columns = ["measurement_id", "test_type", "measurement", "result"]
    for chunk in pd.read_csv(path, usecols=columns, chunksize=chunksize, dtype={"result": str, "test_type": str}):
        chunk = chunk[chunk["measurement"].isin(MEASURES)]
        kind = chunk["test_type"].fillna("").str.strip().str.lower()
        types.update(kind.unique())
        chunk = chunk[(kind == "tte") | kind.str.contains("transthoracic")]
        value = pd.to_numeric(chunk["result"], errors="coerce")
        kept.append(chunk[["measurement_id", "measurement"]].assign(value=value.where(value.between(*PLAUSIBLE))))
    rows = pd.concat(kept, ignore_index=True).dropna() if kept else pd.DataFrame()
    if rows.empty:
        raise ValueError(f"no usable transthoracic EF values found; test types seen: {sorted(types)}")

    wide = rows.pivot_table(index="measurement_id", columns="measurement", values="value", aggfunc="median")
    wide = wide.reindex(columns=MEASURES)
    wide["lvef"] = wide["lvef"].where(wide["lvef_upper"].isna(), (wide["lvef"] + wide["lvef_upper"]) / 2)

    out = pd.DataFrame({"ef_true": np.nan, "method": None}, index=wide.index)
    for method in METHODS:
        use = out["ef_true"].isna() & wide[method].notna()
        out.loc[use, "ef_true"] = wide.loc[use, method]
        out.loc[use, "method"] = method
    return out.dropna(subset="ef_true").reset_index()


def read_exams(measurement_path, study_list_path):
    """Studies that have both video and an EF label, one row each, ready for make_pairs."""
    studies = pd.read_csv(
        study_list_path, usecols=["subject_id", "study_id", "study_datetime", "measurement_id"]
    ).dropna(subset="measurement_id")
    exams = studies.merge(read_ef(measurement_path), on="measurement_id", validate="many_to_one")
    exams["time"] = pd.to_datetime(exams.pop("study_datetime"))
    exams = exams.rename(columns={"subject_id": "patient_id"}).sort_values(["patient_id", "time", "study_id"])
    # One report can sit within two days of two studies. Counting it twice would
    # invent a pair with exactly zero change.
    return exams.drop_duplicates("measurement_id").drop_duplicates(["patient_id", "time"]).reset_index(drop=True)


def feasibility(exams, concern=10.0):
    """Totals that say whether there are enough repeat scans to go on."""
    from .pairs import make_pairs

    pairs = make_pairs(exams, carry=("ef_true", "method"))
    same = pairs["method_before"] == pairs["method_after"]
    fall = pairs["ef_true_change"] <= -concern
    return {
        "exams with video and EF": len(exams),
        "patients": exams["patient_id"].nunique(),
        "patients with a repeat scan": pairs["patient_id"].nunique(),
        "pairs against the first scan": len(pairs),
        "pairs measured the same way": int(same.sum()),
        f"same-method pairs falling {concern:g}+ points": int((same & fall).sum()),
        "patients behind those falls": pairs.loc[same & fall, "patient_id"].nunique(),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Count usable repeat scans in MIMIC-IV-Echo. Prints totals only.")
    parser.add_argument("structured_measurement")
    parser.add_argument("echo_study_list")
    args = parser.parse_args(argv)
    for name, value in feasibility(read_exams(args.structured_measurement, args.echo_study_list)).items():
        print(f"{name:<45}{value:>10,}")


if __name__ == "__main__":
    main()
