import pickle
import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("cv2")
from ironheart import echonet as te  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    return te.make_demo_dataset(tmp_path_factory.mktemp("demo") / "nested" / "EchoNet-Dynamic", n=6)


@pytest.fixture(scope="module")
def weights(tmp_path_factory):
    """Random weights saved the way the authors saved theirs: old format, old NumPy name, 'module.' prefix."""
    torch.manual_seed(0)
    state = {f"module.{k}": v for k, v in te.build_model().state_dict().items()}
    path = tmp_path_factory.mktemp("weights") / "w.pt"
    torch.save(
        {"epoch": 1, "best_loss": 2.0, "r2": np.float64(0.8), "state_dict": state},
        path,
        _use_new_zipfile_serialization=False,
    )
    raw = path.read_bytes()
    assert b"numpy._core.multiarray" in raw
    path.write_bytes(raw.replace(b"numpy._core.multiarray", b"numpy.core.multiarray", 1))
    return path


def test_notebook_is_up_to_date():
    built = runpy.run_path(str(ROOT / "notebooks" / "build.py"))["build"]()
    assert (ROOT / "notebooks" / "echonet_check.ipynb").read_text(encoding="utf8") == built, (
        "run: python notebooks/build.py"
    )


def test_dataset_is_found_and_split(demo):
    folder = te.find_dataset(demo.parents[1])
    assert folder == demo
    train, test = te.read_split(folder, "train"), te.read_split(folder, "TEST")
    assert len(train) == len(test) == 3
    assert not set(train["file"]) & set(test["file"])
    with pytest.raises(ValueError):
        te.read_split(folder, "nope")


def test_missing_videos_are_reported(tmp_path):
    folder = te.make_demo_dataset(tmp_path, n=2)
    (folder / "Videos" / "DEMO001.avi").unlink()
    with pytest.raises(FileNotFoundError, match="1 of 1"):
        te.read_split(folder, "TEST")


def test_clips_take_every_second_frame_and_reach_both_ends():
    frames = 150
    video = np.zeros((frames, te.SIZE, te.SIZE, 3), np.uint8) + np.arange(frames, dtype=np.uint8)[:, None, None, None]
    clips = te.make_clips(video, np.float32([10, 10, 10]), np.float32([2, 2, 2]), 5)
    assert clips.shape == (5, 3, 32, 112, 112)
    seen = clips[:, 0, :, 0, 0] * 2 + 10
    assert (np.diff(seen, axis=1) == 2).all()
    assert seen[0, 0] == 0
    assert seen[-1, -1] == frames - 1


@pytest.mark.parametrize("frames", [1, 40, 63, 64, 65])
def test_short_videos_are_padded_with_average_grey(frames):
    video = np.full((frames, te.SIZE, te.SIZE, 3), 50, np.uint8)
    clips = te.make_clips(video, np.float32([10] * 3), np.float32([2] * 3), 4)
    assert clips.shape[:3] == (4, 3, 32)
    real = (clips[0, 0, :, 0, 0] == 20).sum()
    assert real == min(32, (frames + 1) // 2)
    assert set(np.unique(clips)) <= {0.0, 20.0}


def test_pixel_stats_match_direct_calculation(demo):
    paths = te.read_split(demo, "TRAIN")["path"]
    pixels = np.concatenate([te.load_video(p).reshape(-1, 3) for p in paths]).astype(float)
    mean, std = te.pixel_stats(paths)
    np.testing.assert_allclose(mean, pixels.mean(axis=0), rtol=1e-5)
    np.testing.assert_allclose(std, pixels.std(axis=0), rtol=1e-5)


def test_weights_load_exactly_and_bad_ones_are_refused(weights, tmp_path):
    torch.manual_seed(0)
    expected = te.build_model().state_dict()
    loaded = te.load_model(weights).state_dict()
    assert all(torch.equal(expected[k], loaded[k]) for k in expected)

    state = {f"module.{k}": v for k, v in expected.items() if k != "fc.bias"}
    torch.save({"state_dict": state}, tmp_path / "bad.pt")
    with pytest.raises(RuntimeError, match=r"fc\.bias"):
        te.load_model(tmp_path / "bad.pt")


@pytest.mark.parametrize("old_format", [True, False])
def test_weights_file_cannot_run_code(tmp_path, old_format):
    class Trap:
        def __reduce__(self):
            return Path.touch, (tmp_path / "ran",)

    torch.save({"state_dict": Trap()}, tmp_path / "trap.pt", _use_new_zipfile_serialization=not old_format)
    with pytest.raises(pickle.UnpicklingError, match="not allowed"):
        te.load_model(tmp_path / "trap.pt")
    assert not (tmp_path / "ran").exists()


def test_predictions_belong_to_the_right_video(demo, weights):
    model = te.load_model(weights)
    test = te.read_split(demo, "TEST")
    mean, std = te.pixel_stats(te.read_split(demo, "TRAIN")["path"])
    clips = te.predict(model, test, mean, std, n_clips=2, batch_videos=2, workers=0)
    row = test.iloc[-1]
    with torch.inference_mode():
        alone = model(torch.from_numpy(te.make_clips(te.load_video(row["path"]), mean, std, 2))).numpy().ravel()
    got = clips.loc[clips["file"] == row["file"], "ef_pred"].to_numpy()
    np.testing.assert_allclose(got, alone[: len(got)], atol=1e-4)
    assert te.per_video(test, clips)["file"].tolist() == test["file"].tolist()


def test_summary_on_a_known_case():
    rng = np.random.default_rng(0)
    true = rng.uniform(20, 75, 4000)
    table = pd.DataFrame({"ef_true": true, "ef_pred": 20 + 0.6 * true, "clip_sd": 1.5})
    s = te.summarise(table)
    assert s["slope"] == pytest.approx(0.6)
    assert s["clip_sd"] == pytest.approx(1.5)
    assert s["mae"] == pytest.approx(np.abs(20 - 0.4 * true).mean())
    assert s["mae_low"] < s["mae"] < s["mae_high"]
    bias = te.bias_by_range(table)
    assert bias["videos"].sum() == 4000
    assert bias.loc["under 40", "average_error"] > 0 > bias.loc["55 and over", "average_error"]
