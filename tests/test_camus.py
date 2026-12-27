"""CAMUS loader, checked on made-up files in the same format."""

import numpy as np
import pytest

nibabel = pytest.importorskip("nibabel")
pytest.importorskip("torch")

from ironheart import camus  # noqa: E402


def write_patient(root, name, frames, full, squeezed, ef=55, wide=90, tall=70, zoom=(0.3, 0.3, 1)):
    folder = root / name
    folder.mkdir(parents=True)
    (folder / "Info_4CH.cfg").write_text(
        f"ED: {full}\nES: {squeezed}\nNbFrame: {frames}\nSex: F\nAge: 60\nImageQuality: Good\nEF: {ef}\n"
    )
    video = np.zeros((wide, tall, frames), np.float32) + 10 * np.arange(frames)
    image = nibabel.Nifti1Image(video, np.diag([*zoom, 1]))
    nibabel.save(image, folder / f"{name}_4CH_half_sequence.nii.gz")


def test_reads_patients_and_puts_backward_files_in_order(tmp_path):
    write_patient(tmp_path, "patient0001", 6, 1, 6, ef=61)
    write_patient(tmp_path, "patient0002", 6, 6, 1, ef=30)
    table = camus.read_patients(tmp_path)
    assert table["ef_true"].tolist() == [61, 30]
    forward, backward = (camus.load_half_beat(p.path, p.full, p.squeezed) for p in table.itertuples())
    assert forward.shape == backward.shape == (6, 70, 90)
    assert forward[:, 0, 0].tolist() == [0, 10, 20, 30, 40, 50]
    assert backward[:, 0, 0].tolist() == [50, 40, 30, 20, 10, 0]


def test_uneven_pixels_and_missing_files_are_refused(tmp_path):
    write_patient(tmp_path, "patient0001", 4, 1, 4, zoom=(0.3, 0.15, 1))
    p = camus.read_patients(tmp_path).iloc[0]
    with pytest.raises(ValueError, match="uneven"):
        camus.load_half_beat(p.path, p.full, p.squeezed)
    (tmp_path / "patient0001" / "patient0001_4CH_half_sequence.nii.gz").unlink()
    with pytest.raises(FileNotFoundError):
        camus.read_patients(tmp_path)


def test_video_squeezes_then_fills_and_repeats():
    small = np.zeros((9, 112, 112), np.uint8) + (20 * np.arange(9, dtype=np.uint8))[:, None, None]
    video = camus.to_video(small)
    assert video.shape == (100, 112, 112, 3) and video.dtype == np.uint8
    level = video[:, 50, 56, 0].astype(int)
    assert level[0] == 0 and level[17] == 160
    assert np.all(np.diff(level[:18]) >= 0) and np.all(np.diff(level[17:50]) <= 0)
    assert np.array_equal(level[:50], level[50:])


def test_square_keeps_the_probe_on_top_and_centred():
    frame = np.zeros((60, 100), np.uint8)
    frame[:6, 47:53] = 255
    for crop in (True, False):
        small = camus.to_square(frame, crop)
        y, x = np.nonzero(small > 100)
        assert small.shape == (112, 112) and y.min() == 0 and abs(x.mean() - 55.5) < 1
    assert not camus.to_square(np.full((60, 100), 200, np.uint8), crop=False)[-20:].any()
    assert camus.to_square(np.full((60, 100), 200, np.uint8), crop=True).min() == 200


def test_disc_volume_matches_a_known_shape_at_any_tilt():
    x, y = np.mgrid[:400, :400] - 200.0
    for tilt in (0, 0.4, 1.3):
        along, across = x * np.cos(tilt) + y * np.sin(tilt), y * np.cos(tilt) - x * np.sin(tilt)
        mask = (along / 150) ** 2 + (across / 60) ** 2 <= 1
        assert camus.disc_volume(mask) == pytest.approx(4 / 3 * np.pi * 150 * 60 * 60, rel=0.02)


def test_traced_ef_uses_the_right_frames_and_label(tmp_path):
    x, y = np.mgrid[:300, :300] - 150.0
    frames = [(x / 120) ** 2 + (y / width) ** 2 <= 1 for width in (60, 50, 60 * np.sqrt(0.4))]
    tracing = np.stack([np.where(f, 1, 2) for f in frames], axis=2).astype(np.uint8)  # 2 is the muscle
    nibabel.save(nibabel.Nifti1Image(tracing, np.eye(4)), tmp_path / "a_gt.nii.gz")
    assert camus.traced_ef(tmp_path / "a.nii.gz", 0, 2) == pytest.approx(60, abs=1)
