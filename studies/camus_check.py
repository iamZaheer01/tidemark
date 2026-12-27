"""How far off is the public EchoNet model on real scans from another hospital?

    python studies/camus_check.py read data/camus data/r2plus1d_18_32_2_pretrained.pt
    python studies/camus_check.py trace data/camus
    python studies/camus_check.py report

`read` runs the model and keeps its answers in data/, which is never committed.
`trace` works out EF from the human tracings of the one view the model sees.
`report` prints totals only.

Settled before looking at any result: the main reading is "main" below. The others
show how much the answer depends on how the half-beat videos were filled out.
`trace` was added after the first results, to find out where the error comes from.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ironheart import CANT_TELL, DROP, NO_DROP, ChangeDetector, smallest_trustworthy_drop  # noqa: E402

READINGS = {
    "main": {},
    "whole width kept": {"crop": False},
    "fills as fast as it squeezes": {"fill": 17},
}
SPLITS = 500


def answers(name):
    return ROOT / "data" / f"camus-{name.replace(' ', '-')}.csv"


def read(folder, weights):
    import torch

    from ironheart import camus, echonet

    patients = camus.read_patients(folder)
    small = {True: [], False: []}  # with and without the sides cropped
    for p in patients.itertuples():
        half = camus.load_half_beat(p.path, p.full, p.squeezed)
        for crop, kept in small.items():
            kept.append(np.stack([camus.to_square(f, crop) for f in half]))
    model = echonet.load_model(weights)
    for name, options in READINGS.items():
        speed = {k: v for k, v in options.items() if k != "crop"}
        beats = [camus.to_video(s, beats=1, **speed) for s in small[options.get("crop", True)]]
        # The model was trained on videos scaled to average 0 and spread 1.
        # EchoNet's own figures need its dataset, so CAMUS supplies them here.
        sums = np.array([(b[..., 0].size, b[..., 0].sum(dtype=float), (b[..., 0] ** 2.0).sum()) for b in beats])
        count, total, squares = sums.sum(axis=0)
        mean = np.float32(total / count)
        std = np.float32(np.sqrt(squares / count - (total / count) ** 2))
        rows = []
        with torch.inference_mode():
            for i, beat in enumerate(beats):
                video = np.concatenate([beat] * 3)
                clips = echonet.make_clips(video, mean, std, 2 if name == "main" else 1)
                ef = model(torch.from_numpy(clips.astype(np.float32))).numpy().ravel()
                rows.append({"ef_pred": ef.mean(), "clip_sd": ef.std(ddof=1) if len(ef) > 1 else 0.0})
                if i % 50 == 0:
                    print(f"{name}: {i} of {len(beats)}", flush=True)
        table = pd.concat([patients[["file", "ef_true", "quality"]], pd.DataFrame(rows)], axis=1)
        table.to_csv(answers(name), index=False)


def trace_one(job):
    from ironheart import camus

    return camus.traced_ef(*job)


def trace(folder):
    from ironheart import camus

    patients = camus.read_patients(folder)
    with ProcessPoolExecutor(8) as pool:
        jobs = zip(patients["path"], patients["full"], patients["squeezed"], strict=True)
        patients["traced"] = list(pool.map(trace_one, jobs, chunksize=10))
    patients[["file", "traced"]].to_csv(answers("traced"), index=False)


def stand_in_pairs(table, seed):
    """Pair up different patients at random, as if the second were a later scan of the first."""
    order = np.random.default_rng(seed).permutation(len(table))
    half = len(table) // 2
    first, second = table.iloc[order[:half]], table.iloc[order[half : 2 * half]]
    return tuple(second[c].to_numpy() - first[c].to_numpy() for c in ("ef_pred", "ef_true"))


def pair_scores(table):
    """Learn from half the pairs, answer the other half. Averages over many random pairings."""
    out = []
    for seed in range(SPLITS):
        said, truth = stand_in_pairs(table, seed)
        cut = len(said) // 2
        ours = ChangeDetector().fit(said[:cut], truth[:cut]).decide(said[cut:])
        rule = np.where(said[cut:] <= -10, DROP, NO_DROP)
        stable, big = np.abs(truth[cut:]) < 5, truth[cut:] <= -10
        wanted = ((stable, DROP), (big, DROP), (big, NO_DROP))
        out.append([[*(np.mean(c[who] == a) for who, a in wanted), np.mean(c == CANT_TELL)] for c in (rule, ours)])
    return np.mean(out, axis=0)


def report():
    from ironheart.echonet import bias_by_range, summarise

    tables = {name: pd.read_csv(answers(name)) for name in READINGS if answers(name).exists()}
    print(f"{'':<32}{'patients':>9}{'average error':>22}{'bias':>7}{'spread':>8}{'slope':>7}{'r2':>7}")

    def row(name, t):
        s, e = summarise(t), t["ef_pred"] - t["ef_true"]
        size = f"{s['mae']:.1f} ({s['mae_low']:.1f} to {s['mae_high']:.1f})"
        print(f"{name:<32}{len(t):>9}{size:>22}{e.mean():>7.1f}{e.std():>8.1f}{s['slope']:>7.2f}{s['r2']:>7.2f}")

    for name, t in tables.items():
        row(name, t)
    main_table = tables["main"]
    row("always guessing the average", main_table.assign(ef_pred=main_table["ef_true"].mean()))
    for quality, t in main_table.groupby("quality"):
        row(f"  {quality.lower()} pictures", t)
    if answers("traced").exists():
        traced = main_table.merge(pd.read_csv(answers("traced")), on="file", validate="one_to_one")
        print("\nAgainst the human tracing of the same single view")
        row("  the model", traced.assign(ef_true=traced["traced"]))
        row("  the tracing against the label", traced.assign(ef_pred=traced["traced"]))
    print("\n" + bias_by_range(main_table).round(1).to_string())

    print("\nPretend pairs: two different patients treated as two scans of one")
    print(f"{'':<16}{'false alarms':>14}{'caught':>9}{'cleared':>9}{'cant tell':>11}")
    for name, r in zip(("10-point rule", "Ironheart"), pair_scores(main_table), strict=True):
        print(f"{name:<16}{100 * r[0]:>13.1f}%{100 * r[1]:>8.1f}%{100 * r[2]:>8.1f}%{100 * r[3]:>10.1f}%")
    slope = summarise(main_table)["slope"]
    error = (main_table["ef_pred"] - slope * main_table["ef_true"]).to_numpy()
    rng = np.random.default_rng(0)
    noise = np.concatenate([rng.permutation(error) - error for _ in range(200)])
    needed = smallest_trustworthy_drop(noise, slope)
    print(f"\nSmallest fall caught 80% of the time: {needed:.1f} points")
    print("Likely far too high: errors that stay with one person cancel out between two scans, but not here.")


if __name__ == "__main__":
    if sys.argv[1:2] == ["read"] and len(sys.argv) == 4:
        read(*sys.argv[2:])
    elif sys.argv[1:2] == ["trace"] and len(sys.argv) == 3:
        trace(sys.argv[2])
    elif sys.argv[1:] == ["report"]:
        report()
    else:
        sys.exit(__doc__)
