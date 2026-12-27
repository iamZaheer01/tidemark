"""Write notebooks/echonet_check.ipynb. Run again after changing ironheart/echonet.py.

    python notebooks/build.py

The notebook carries a copy of that file, so it works in Colab on its own.
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODULE = HERE.parent / "ironheart" / "echonet.py"
NOTEBOOK = HERE / "echonet_check.ipynb"

INTRO = """
# Ironheart: does the public heart model work the way its authors say?

This runs the published EchoNet-Dynamic model on its own test videos and compares the error with the paper. If they match, the setup is right and the model can be trusted for the next step, which is comparing two scans of one patient.

**Before you start**
1. Choose **Runtime > Change runtime type > T4 GPU**.
2. Run it once as it is. `DEMO = True` uses cartoon videos, so no patient data is needed. It checks that everything works, and its accuracy means nothing.
3. When you have the real dataset, put the zip in your own private Google Drive, set `DEMO = False`, and run it again.

**Rules for the real data.** It is for personal, non-commercial research. Do not share the zip, the videos, or the saved predictions. Clear the outputs (**Edit > Clear all outputs**) before this notebook goes anywhere public.
"""

SETTINGS = """
DEMO = True  # False once you have the real dataset

ZIP_PATH = "/content/drive/MyDrive/EchoNet-Dynamic.zip"  # where your zip is in Drive
SAVE_TO = "/content/drive/MyDrive/ironheart"  # predictions go here, in your private Drive
N_CLIPS = 10  # clips per video, spread evenly
LIMIT = None  # try 50 first for a quick look, then None for every test video
"""

SETUP = """
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
from tqdm.auto import tqdm

import ironheart_echonet as te

device = "cuda" if torch.cuda.is_available() else "cpu"
print("GPU:", torch.cuda.get_device_name() if device == "cuda" else "none")
if device == "cpu" and not DEMO:
    raise SystemExit("Choose Runtime > Change runtime type > T4 GPU, then run again.")
"""

DATA = """
if DEMO:
    folder = te.make_demo_dataset("demo_data")
else:
    from google.colab import drive

    drive.mount("/content/drive")
    if not Path("/content/echonet").exists():
        # Unpacked on Colab's own disk, which is much faster than Drive and wiped afterwards.
        !unzip -q "{ZIP_PATH}" -d /content/echonet
    folder = te.find_dataset("/content/echonet")

train, test = te.read_split(folder, "TRAIN"), te.read_split(folder, "TEST")
if LIMIT:
    test = test.sample(min(LIMIT, len(test)), random_state=0).reset_index(drop=True)
print(f"{len(train):,} training videos, {len(test):,} test videos to run")
"""

WEIGHTS = """
weights = Path("echonet_weights.pt")
if not weights.exists():
    torch.hub.download_url_to_file(te.WEIGHTS_URL, str(weights))
    if weights.stat().st_size != te.WEIGHTS_BYTES:
        weights.unlink()
        raise RuntimeError("The download is incomplete. Run this cell again.")
model = te.load_model(weights, device)
print("Model loaded")
"""

RUN = """
# The model expects brightness scaled the way it was in training, so measure it on training videos.
mean, std = te.pixel_stats(train["path"])
clips = te.predict(model, test, mean, std, N_CLIPS, progress=tqdm)
table = te.per_video(test, clips)
print(f"{len(clips):,} clips from {len(table):,} videos")
"""

RESULTS = """
s = te.summarise(table)
print(f"Average error (MAE)   {s['mae']:.2f} points, 95% interval {s['mae_low']:.2f} to {s['mae_high']:.2f}")
print(f"RMSE                  {s['rmse']:.2f}")
print(f"R squared             {s['r2']:.2f}")
print(f"Paper's average error {te.PUBLISHED_MAE}")
print()
if DEMO:
    print("DEMO: everything ran. These accuracy numbers mean nothing.")
elif LIMIT:
    print("Quick look only. Set LIMIT = None before comparing with the paper.")
elif abs(s["mae"] - te.PUBLISHED_MAE) <= 0.5:
    print("MATCH: within 0.5 points of the paper. The setup is right.")
else:
    print("NO MATCH: more than 0.5 points from the paper. Do not use this setup until the reason is found.")
"""

IRONHEART_MD = """
## What this tells Ironheart

- **Slope:** how many points the model moves for each point of human-read EF. Below 1 means it plays down differences, which could hide a real fall. The simulator currently assumes 0.67. This slope compares different patients, so it is a clue about change over time, not a measurement of it.
- **Spread between clips:** noise inside one visit. Noise between two visits is larger, and this dataset cannot show it because each patient has only one video.
- **Error by group:** a positive number for weak hearts means the model makes them look healthier than they are.
"""

IRONHEART = """
print(f"Slope                 {s['slope']:.2f}")
print(f"Spread between clips  {s['clip_sd']:.2f} points")
te.bias_by_range(table).round(2)
"""

CHART = """
fig, ax = plt.subplots(figsize=(5, 5))
ax.plot([0, 100], [0, 100], color="#c2c2c2", lw=1)
ax.scatter(table["ef_true"], table["ef_pred"], s=64 if DEMO else 9, color="#257de0", alpha=1 if DEMO else 0.45, lw=0)
ax.set(xlim=(0, 100), ylim=(0, 100), xlabel="Human EF (%)", ylabel="Model EF (%)")
ax.set_title("Model against human reading" + (" (demo cartoons)" if DEMO else ""), loc="left")
ax.grid(color="#e7e7e7", lw=0.8)
ax.set_axisbelow(True)
ax.spines[:].set_visible(False)
ax.tick_params(length=0, colors="#666666")
plt.show()
"""

SAVE = """
if DEMO:
    print("Demo: nothing saved.")
else:
    Path(SAVE_TO).mkdir(parents=True, exist_ok=True)
    clips.to_csv(Path(SAVE_TO) / "echonet_clips.csv", index=False)
    pd.Series(s).to_csv(Path(SAVE_TO) / "echonet_summary.csv", header=False)
    print("Saved to your Drive:", SAVE_TO)
    print("echonet_clips.csv has one row per clip. Keep it private. Only the summary totals can be shared.")
"""


def cell(kind, text):
    out = {"cell_type": kind, "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}
    return out | ({"execution_count": None, "outputs": []} if kind == "code" else {})


def build():
    module = "%%writefile ironheart_echonet.py\n" + MODULE.read_text(encoding="utf8")
    cells = [
        cell("markdown", INTRO),
        cell("code", SETTINGS),
        cell(
            "markdown", "## 1. Set up\n\nThe next cell is a copy of `ironheart/echonet.py`. You do not need to edit it."
        ),
        cell("code", module) | {"metadata": {"cellView": "form", "collapsed": True}},
        cell("code", SETUP),
        cell("markdown", "## 2. Get the videos\n\nWith the real dataset, Google will ask for access to your Drive."),
        cell("code", DATA),
        cell("markdown", "## 3. Get the model\n\nDownloads 250 MB from the authors' GitHub release."),
        cell("code", WEIGHTS),
        cell("markdown", "## 4. Run it"),
        cell("code", RUN),
        cell("markdown", "## 5. Compare with the paper"),
        cell("code", RESULTS),
        cell("code", CHART),
        cell("markdown", IRONHEART_MD),
        cell("code", IRONHEART),
        cell("markdown", "## 6. Save"),
        cell("code", SAVE),
    ]
    for i, c in enumerate(cells):
        c["id"] = f"cell-{i:02d}"
    meta = {
        "accelerator": "GPU",
        "colab": {"gpuType": "T4", "provenance": []},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    }
    return json.dumps({"cells": cells, "metadata": meta, "nbformat": 4, "nbformat_minor": 5}, indent=1) + "\n"


if __name__ == "__main__":
    NOTEBOOK.write_text(build(), encoding="utf8", newline="\n")
    print("Wrote", NOTEBOOK.name)
