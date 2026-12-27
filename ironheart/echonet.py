"""Run the published EchoNet-Dynamic model and measure how it behaves.

Written from the paper and the model's documented settings. No EchoNet code is
included here: its licence does not allow redistribution. The weights are
downloaded from the authors' own release page.

This file has no imports from the rest of Ironheart, because the Colab notebook
carries a copy of it.
"""

import codecs
import collections
import pickle
import types
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torchvision

WEIGHTS_URL = "https://github.com/echonet/dynamic/releases/download/v1.0.0/r2plus1d_18_32_2_pretrained.pt"
WEIGHTS_BYTES = 250_572_083
PUBLISHED_MAE = 4.1  # test split, Ouyang et al., Nature 2020

FRAMES = 32  # frames per clip
STEP = 2  # take every 2nd frame
SIZE = 112  # pixels
NEEDED = FRAMES * STEP


# --- data ----------------------------------------------------------------------


def find_dataset(root):
    """Folder holding FileList.csv and Videos/, wherever the archive put it."""
    for listing in sorted(Path(root).rglob("FileList.csv")):
        if (listing.parent / "Videos").is_dir():
            return listing.parent
    raise FileNotFoundError(f"no folder with FileList.csv and Videos/ under {root}")


def read_split(folder, split):
    """Paths and human EF for one split: columns file, path, ef_true."""
    table = pd.read_csv(Path(folder) / "FileList.csv")
    table = table[table["Split"].str.upper() == split.upper()]
    if table.empty:
        raise ValueError(f"no videos in split {split!r}")
    names = [n if n.lower().endswith(".avi") else f"{n}.avi" for n in table["FileName"].astype(str)]
    out = pd.DataFrame({"file": names, "ef_true": table["EF"].to_numpy(dtype=float)})
    out["path"] = [str(Path(folder) / "Videos" / n) for n in names]
    missing = sum(not Path(p).exists() for p in out["path"])
    if missing:
        raise FileNotFoundError(f"{missing} of {len(out)} {split} videos are missing; was the archive fully unpacked?")
    return out


def load_video(path):
    """Video as uint8 RGB, shape (frames, height, width, 3)."""
    capture = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    capture.release()
    if not frames:
        raise ValueError(f"could not read any frame from {path}")
    video = np.stack(frames)
    if video.shape[1:3] != (SIZE, SIZE):
        raise ValueError(f"expected {SIZE}x{SIZE} pixels, got {video.shape[1]}x{video.shape[2]}")
    return video


def pixel_stats(paths, sample=128, seed=0):
    """Mean and standard deviation per colour channel, from training videos."""
    paths = np.array([str(p) for p in paths])
    if len(paths) > sample:
        paths = np.random.default_rng(seed).choice(paths, sample, replace=False)
    count, total, squares = 0, np.zeros(3), np.zeros(3)
    for path in paths:
        pixels = load_video(path).reshape(-1, 3).astype(np.float64)
        count += len(pixels)
        total += pixels.sum(axis=0)
        squares += (pixels**2).sum(axis=0)
    mean = total / count
    return mean.astype(np.float32), np.sqrt(squares / count - mean**2).astype(np.float32)


def clip_starts(n_frames, n_clips):
    """First frame of each clip, spread evenly over the video. Short videos repeat a start."""
    last = max(n_frames, NEEDED) - (FRAMES - 1) * STEP - 1
    return np.linspace(0, last, n_clips).round().astype(int)


def make_clips(video, mean, std, n_clips):
    """Normalised clips, shape (clips, 3, FRAMES, SIZE, SIZE)."""
    x = (video.astype(np.float32) - mean) / std
    if len(x) < NEEDED:  # zero is the average grey once normalised
        x = np.concatenate([x, np.zeros((NEEDED - len(x), *x.shape[1:]), np.float32)])
    index = clip_starts(len(video), n_clips)[:, None] + STEP * np.arange(FRAMES)
    return x[index].transpose(0, 4, 1, 2, 3)


class Clips(torch.utils.data.Dataset):
    def __init__(self, paths, mean, std, n_clips):
        self.paths, self.mean, self.std, self.n_clips = list(paths), mean, std, n_clips

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        video = load_video(self.paths[i])
        return i, clip_starts(len(video), self.n_clips), make_clips(video, self.mean, self.std, self.n_clips)


# --- model ---------------------------------------------------------------------


def build_model():
    model = torchvision.models.video.r2plus1d_18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, 1)
    return model


# The weights are in PyTorch's old format, which its own safe loader does not accept.
# A normal load would run any code hidden in the file, so only these are let through.
# They are everything the published file asks for, apart from plain number storage.
ALLOWED = {
    ("collections", "OrderedDict"): collections.OrderedDict,
    ("torch._utils", "_rebuild_tensor_v2"): torch._utils._rebuild_tensor_v2,
    ("numpy", "dtype"): np.dtype,
    ("numpy.core.multiarray", "scalar"): np.float64(0).__reduce__()[0],
    ("_codecs", "encode"): codecs.encode,
}


class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in ALLOWED:
            raise pickle.UnpicklingError(f"the weights file asks for {module}.{name}, which is not allowed")
        return ALLOWED[module, name]


safe_pickle = types.ModuleType("safe_pickle")
safe_pickle.Unpickler = SafeUnpickler
safe_pickle.load = lambda file, **options: SafeUnpickler(file, **options).load()


def load_model(path, device="cpu"):
    """The published network with its trained weights, ready to predict."""
    state = torch.load(path, map_location="cpu", pickle_module=safe_pickle, weights_only=False)["state_dict"]
    model = build_model()
    # Strict by default: any missing or unexpected weight is an error.
    model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()})
    return model.to(device).eval()


@torch.inference_mode()
def predict(model, videos, mean, std, n_clips=10, batch_videos=4, workers=2, progress=lambda x: x):
    """EF for every clip of every video: columns file, start, ef_pred."""
    device = next(model.parameters()).device
    loader = torch.utils.data.DataLoader(
        Clips(videos["path"], mean, std, n_clips), batch_size=batch_videos, num_workers=workers
    )
    names, rows = videos["file"].to_numpy(), []
    for index, starts, clips in progress(loader):
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            ef = model(clips.flatten(0, 1).to(device))
        ef = ef.float().cpu().numpy().reshape(len(index), n_clips)
        for i, s, e in zip(index.numpy(), starts.numpy(), ef, strict=True):
            rows.append(pd.DataFrame({"file": names[i], "start": s, "ef_pred": e}))
    # A short video yields the same clip more than once. Counting repeats would hide noise.
    return pd.concat(rows, ignore_index=True).drop_duplicates(["file", "start"]).reset_index(drop=True)


# --- results -------------------------------------------------------------------


def per_video(videos, clips):
    """One row per video: human EF, average prediction, spread between its clips."""
    grouped = clips.groupby("file")["ef_pred"].agg(ef_pred="mean", clip_sd="std", clips="size")
    return videos[["file", "ef_true"]].merge(grouped, on="file", validate="one_to_one")


def summarise(table, repeats=2000, seed=0):
    """Totals only. Slope is points of predicted EF per point of human EF."""
    true, pred = table["ef_true"].to_numpy(), table["ef_pred"].to_numpy()
    error = pred - true
    draws = np.random.default_rng(seed).choice(np.abs(error), (repeats, len(error))).mean(axis=1)
    return {
        "videos": len(table),
        "mae": float(np.abs(error).mean()),
        "mae_low": float(np.quantile(draws, 0.025)),
        "mae_high": float(np.quantile(draws, 0.975)),
        "rmse": float(np.sqrt((error**2).mean())),
        "r2": float(1 - (error**2).sum() / ((true - true.mean()) ** 2).sum()),
        "slope": float(np.polyfit(true, pred, 1)[0]),
        "clip_sd": float(np.sqrt((table["clip_sd"] ** 2).mean())),
    }


def bias_by_range(table, edges=(0, 40, 55, 101)):
    """Average error in low, borderline and normal hearts. Positive means EF is overestimated."""
    names = [f"under {edges[1]}", f"{edges[1]} to {edges[2]}", f"{edges[2]} and over"]
    group = pd.cut(table["ef_true"], edges, right=False, labels=names)
    error = table["ef_pred"] - table["ef_true"]
    return error.groupby(group, observed=False).agg(videos="size", average_error="mean").rename_axis("human EF")


# --- demo ----------------------------------------------------------------------


def make_demo_dataset(root, n=12, seed=0):
    """Cartoon videos in the dataset's format, to try the notebook without patient data."""
    rng = np.random.default_rng(seed)
    root = Path(root)
    (root / "Videos").mkdir(parents=True, exist_ok=True)
    rows = []
    yy, xx = np.mgrid[:SIZE, :SIZE]
    for i in range(n):
        ef, frames = float(rng.uniform(25, 70)), int(rng.integers(50, 160))
        writer = cv2.VideoWriter(
            str(root / "Videos" / f"DEMO{i:03d}.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 50, (SIZE, SIZE)
        )
        for t in range(frames):
            radius = 28 * (1 - ef / 100 * (0.5 - 0.5 * np.cos(2 * np.pi * t / 45))) ** (1 / 3)
            wall = np.exp(-(((np.hypot(xx - 56, (yy - 50) * 0.7) - radius) / 4) ** 2))
            image = np.clip(170 * wall + rng.normal(15, 8, (SIZE, SIZE)), 0, 255).astype(np.uint8)
            writer.write(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR))
        writer.release()
        rows.append({"FileName": f"DEMO{i:03d}", "EF": ef, "Split": "TRAIN" if i < n // 2 else "TEST"})
    pd.DataFrame(rows).to_csv(root / "FileList.csv", index=False)
    return root
