"""Read CAMUS scans and turn each one into a video the EchoNet model can take.

CAMUS (Leclerc et al., IEEE TMI, 2019) holds one visit for each of 500 patients,
with an EF traced by a human. Its videos cover only half a beat, between the
fullest and the most squeezed frame, and give no frame rate. The model expects
about one full beat at 50 frames a second, so `to_video` plays the squeeze
forwards and then backwards, at the pace of a normal beat.
"""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .echonet import SIZE

# Frames at 50 a second, for a heart beating once a second.
SQUEEZE, FILL = 17, 33


def read_info(path):
    """The `name: value` lines of one Info file."""
    lines = Path(path).read_text().splitlines()
    return {k.strip(): v.strip() for k, v in (line.split(":", 1) for line in lines if ":" in line)}


def read_patients(folder, view="4CH"):
    """One row per patient: file, path, ef_true, quality, full and squeezed frame (counted from 0)."""
    rows = []
    for info_path in sorted(Path(folder).rglob(f"Info_{view}.cfg")):
        name, info = info_path.parent.name, read_info(info_path)
        path = info_path.parent / f"{name}_{view}_half_sequence.nii.gz"
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing; was the download finished?")
        rows.append(
            {
                "file": name,
                "path": str(path),
                "ef_true": float(info["EF"]),
                "quality": info["ImageQuality"],
                "full": int(info["ED"]) - 1,
                "squeezed": int(info["ES"]) - 1,
            }
        )
    if not rows:
        raise FileNotFoundError(f"no Info_{view}.cfg under {folder}")
    return pd.DataFrame(rows)


def load_half_beat(path, full, squeezed):
    """Frames from fullest to most squeezed, shape (frames, height, width). Some files are stored backwards."""
    import nibabel

    image = nibabel.load(path)
    across, down = image.header.get_zooms()[:2]
    if not np.isclose(across, down, rtol=0.01):
        raise ValueError(f"{path} has uneven pixels: {across} by {down}")
    video = np.clip(np.asarray(image.dataobj), 0, 255).round().astype(np.uint8).transpose(2, 1, 0)
    step = 1 if squeezed >= full else -1
    return video[np.arange(full, squeezed + step, step)]


def disc_volume(mask, discs=20):
    """Volume of a traced chamber from one view: a stack of discs along its own long axis, in pixels cubed."""
    points = np.argwhere(mask).astype(float)
    centred = points - points.mean(axis=0)
    axis = np.linalg.eigh(np.cov(centred.T))[1][:, -1]
    along = centred @ axis
    along -= along.min()
    thick = (along.max() + 1) / discs
    widths = np.bincount((along / thick).astype(int), minlength=discs) / thick
    return float(np.pi / 4 * (widths**2).sum() * thick)


def traced_ef(path, full, squeezed):
    """EF from the human tracing that comes with one half-beat video. Label 1 is the left ventricle."""
    import nibabel

    tracing = nibabel.load(str(path).replace(".nii.gz", "_gt.nii.gz")).dataobj
    return 100 * (1 - disc_volume(tracing[..., squeezed] == 1) / disc_volume(tracing[..., full] == 1))


def to_square(frame, crop=True):
    """112 x 112 pixels with the probe at the top. Wide scans lose their sides (crop) or gain a black base (pad)."""
    h, w = frame.shape
    if w > h and crop:
        frame = frame[:, (w - h) // 2 : (w - h) // 2 + h]
    side = max(frame.shape)
    left = (side - frame.shape[1]) // 2
    square = np.zeros((side, side), frame.dtype)
    square[: frame.shape[0], left : left + frame.shape[1]] = frame
    return cv2.resize(square, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def to_video(small, squeeze=SQUEEZE, fill=FILL, beats=2):
    """Whole beats in the model's format, shape (frames, 112, 112, 3), from square frames of the squeeze."""
    last = len(small) - 1
    there = np.linspace(0, last, squeeze, endpoint=False)
    back = np.linspace(last, 0, fill, endpoint=False)
    beat = small[np.concatenate([there, back]).round().astype(int)]
    return np.repeat(np.concatenate([beat] * beats)[..., None], 3, axis=3)
