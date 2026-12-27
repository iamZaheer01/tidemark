import numpy as np
import pandas as pd
import pytest

from ironheart import make_pairs, one_per_patient, split_patients
from ironheart.mimic import feasibility, main, read_ef, read_exams


@pytest.fixture
def exams():
    # Deliberately out of order, with patient 2 scanned only once.
    return pd.DataFrame(
        {
            "patient_id": [1, 2, 1, 3, 1, 3],
            "time": [2, 1, 1, 1, 3, 5],
            "ef_pred": [55.0, 60, 58, 40, 45, 42],
            "scanner": ["A", "A", "A", "B", "B", None],
        }
    )


def test_pairs_against_first_scan(exams):
    pairs = make_pairs(exams)
    assert pairs["patient_id"].tolist() == [1, 1, 3]
    assert pairs["time_before"].tolist() == [1, 1, 1]
    assert pairs["ef_pred_change"].tolist() == [-3, -13, 2]
    assert pairs["scanner_group"].tolist() == ["same scanner", "new scanner", "unknown"]


def test_consecutive_pairs(exams):
    pairs = make_pairs(exams, how="consecutive")
    assert pairs["time_before"].tolist() == [1, 2, 1]
    assert pairs["ef_pred_change"].tolist() == [-3, -10, 2]


def test_pairs_never_cross_patients():
    rng = np.random.default_rng(0)
    table = pd.DataFrame({"patient_id": rng.integers(0, 50, 300), "time": rng.permutation(300)})
    table["ef_pred"] = table["patient_id"] * 1000.0
    for how in ("first", "consecutive"):
        pairs = make_pairs(table, how=how)
        assert (pairs["ef_pred_change"] == 0).all()
        assert (pairs["time_after"] > pairs["time_before"]).all()
        assert len(pairs) == len(table) - table["patient_id"].nunique()


def test_duplicate_or_missing_keys_are_rejected(exams):
    with pytest.raises(ValueError, match="same time"):
        make_pairs(exams.assign(time=1))
    with pytest.raises(ValueError, match="missing"):
        make_pairs(exams.drop(columns="time"))


def test_one_per_patient_and_split(exams):
    assert one_per_patient(make_pairs(exams))["patient_id"].tolist() == [1, 3]
    ids = np.repeat(np.arange(40), 3)
    test = split_patients(ids, 0.25)
    assert not set(ids[test]) & set(ids[~test])
    assert len(set(ids[test])) == 10


# --- MIMIC-IV-Echo, on made-up rows in the documented format -------------------


@pytest.fixture
def mimic_files(tmp_path):
    rows = [
        # id, type, measurement, value
        (1, "TTE", "biplane_lvef", "60"),
        (1, "TTE", "lvef_3d", "50"),  # biplane wins
        (2, "TTE", "biplane_lvef", "45"),
        (3, "TTE", "lvef", "50"),
        (3, "TTE", "lvef_upper", "55"),  # a range, so 52.5
        (4, "TTE", "lvef", "35"),
        (5, "TEE", "biplane_lvef", "20"),  # wrong exam type
        (6, "TTE", "biplane_lvef", "600"),  # typo
        (7, "TTE", "biplane_lvef", ""),  # recorded but empty
        (8, "TTE", "lvot_diam", "2.1"),  # not an EF
    ]
    measures = pd.DataFrame(rows, columns=["measurement_id", "test_type", "measurement", "result"])
    measures["subject_id"], measures["unit"] = 0, "%"
    studies = pd.DataFrame(
        [
            (10, 100, "2180-01-01", 1),
            (10, 101, "2180-06-01", 2),  # biplane to biplane, down 15
            (20, 200, "2180-01-01", 3),
            (20, 201, "2180-02-01", 4),  # same method, down 17.5
            (30, 300, "2180-01-01", 5),  # no usable EF
            (40, 400, "2180-01-01", None),  # no report linked
            (10, 102, "2180-06-02", 2),  # same report as study 101
        ],
        columns=["subject_id", "study_id", "study_datetime", "measurement_id"],
    )
    paths = tmp_path / "structured_measurement.csv", tmp_path / "echo-study-list.csv"
    measures.to_csv(paths[0], index=False)
    studies.to_csv(paths[1], index=False)
    return paths


def test_ef_is_read_by_best_method(mimic_files):
    ef = read_ef(mimic_files[0], chunksize=2).set_index("measurement_id")
    assert ef["ef_true"].to_dict() == {1: 60, 2: 45, 3: 52.5, 4: 35}
    assert ef["method"].to_dict() == {1: "biplane_lvef", 2: "biplane_lvef", 3: "lvef", 4: "lvef"}


def test_exams_and_feasibility(mimic_files):
    exams = read_exams(*mimic_files)
    assert exams["study_id"].tolist() == [100, 101, 200, 201]
    totals = feasibility(exams)
    assert totals["patients with a repeat scan"] == 2
    assert totals["same-method pairs falling 10+ points"] == 2


def test_command_prints_totals_only(mimic_files, capsys):
    main([str(p) for p in mimic_files])
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 7
    assert lines[1].split() == ["patients", "2"]


def test_unknown_exam_labels_fail_loudly(tmp_path):
    path = tmp_path / "m.csv"
    path.write_text("measurement_id,test_type,measurement,result\n1,Echo,biplane_lvef,60\n")
    with pytest.raises(ValueError, match="echo"):
        read_ef(path)
