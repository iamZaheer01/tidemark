"""How does Ironheart behave when the truth is known? Rebuilds every simulated number in the README.

python studies/simulation.py
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from ironheart import CANT_TELL, DROP, NO_DROP, ChangeDetector, smallest_trustworthy_drop  # noqa: E402
from ironheart.simulate import World, simulate_pairs  # noqa: E402

TRIALS = 300  # independent calibration sets, so results are not one lucky draw
N_CAL = 300  # calibration patients per trial
N_TEST = 2000
FALLS = np.arange(0, 26, 2.5)
BASE = World()
WORLDS = {
    "as assumed": BASE,
    "human reading less noisy (1.5 points)": replace(BASE, reference_sd=1.5),
    "human reading noisier (4.5 points)": replace(BASE, reference_sd=4.5),
    "scanners differ more (6 points)": replace(BASE, scanner_sd=6),
    "model does not shrink changes": replace(BASE, response=1.0),
    "real falls twice as common": replace(BASE, drop_rate=0.3),
}


def ten_point_rule(d):
    """What a reader would do with the raw AI numbers: call any reported fall of 10+ points."""
    return np.where(d["ef_pred_change"] <= -10, DROP, NO_DROP)


def fit(world, seed, n=N_CAL, grouped=True):
    cal = simulate_pairs(n, world, seed)
    return ChangeDetector().fit(cal["ef_pred_change"], cal["ef_true_change"], cal["scanner_group"] if grouped else None)


def ironheart(det, d, grouped=True):
    return det.decide(d["ef_pred_change"], d["scanner_group"] if grouped else None)


def score(call, d):
    """Judged against the hidden truth, not against the human reading."""
    stable, big = ~d["is_drop"], d["real_change"] <= -10
    new = d["scanner_group"] == "new scanner"
    return [
        np.mean(call[stable & ~new] == DROP),
        np.mean(call[stable & new] == DROP),
        np.mean(call[big] == DROP),
        np.mean(call[big] == NO_DROP),
        np.mean(call == CANT_TELL),
    ]


def rates(job):
    """Average scores for one world: [10-point rule, Ironheart, Ironheart ignoring scanners]."""
    world, n_cal = job
    out = []
    for t in range(TRIALS):
        test = simulate_pairs(N_TEST, world, seed=1_000_000 + t)
        ours = [score(ironheart(fit(world, t, n_cal, g), test, g), test) for g in (True, False)]
        out.append([score(ten_point_rule(test), test), *ours])
    return np.mean(out, axis=0)


def curve(new_scanner):
    """Chance of the answer "drop" for each size of real fall, on one kind of follow-up."""
    out = []
    dets = [fit(BASE, t) for t in range(TRIALS)]
    for fall in FALLS:
        world = replace(BASE, drop_rate=1, drop_low=fall, drop_high=fall, new_scanner_rate=float(new_scanner))
        test = simulate_pairs(20_000, world, seed=int(fall * 10) + 7)
        out.append(
            (np.mean(ten_point_rule(test) == DROP), np.mean([np.mean(ironheart(d, test) == DROP) for d in dets]))
        )
    return np.array(out)


def trustworthy():
    """Smallest trustworthy fall, from honest repeat visits and from the same-visit shortcut."""
    d = simulate_pairs(400_000, replace(BASE, drop_rate=0), seed=5)
    same = d["scanner_group"] == "same scanner"
    return {
        "two clips from one visit (misleading)": smallest_trustworthy_drop(d["clip_change"], BASE.response),
        "separate visits, same scanner": smallest_trustworthy_drop(d.loc[same, "ef_pred_change"], BASE.response),
        "separate visits, new scanner": smallest_trustworthy_drop(d.loc[~same, "ef_pred_change"], BASE.response),
    }


def main():
    sizes = [50, 100, 300, 1000]
    jobs = [(w, N_CAL) for w in WORLDS.values()] + [(BASE, n) for n in sizes]
    with ProcessPoolExecutor(4) as pool:
        curve_jobs = [pool.submit(curve, flag) for flag in (False, True)]
        results = list(pool.map(rates, jobs))
        curves = [j.result() for j in curve_jobs]

    names = ("alarm same", "alarm new", "caught 10+", "cleared 10+", "cant tell")
    print(" " * 42 + "".join(f"{n:>13}" for n in names))

    def row(name, r):
        print(f"{name:<42}" + "".join(f"{100 * v:>12.1f}%" for v in r))

    for name, r in zip(("10-point rule", "Ironheart", "Ironheart, ignoring scanners"), results[0], strict=True):
        row(name, r)
    print("\nIronheart if the assumptions are wrong")
    for name, r in list(zip(WORLDS, results, strict=False))[1:]:
        row(f"  {name}", r[1])
    print("\nIronheart by number of calibration patients")
    for n, r in zip(sizes, results[len(WORLDS) :], strict=True):
        row(f"  {n}", r[1])
    print("\nSmallest fall caught 80% of the time at 5% false alarms")
    for name, v in trustworthy().items():
        print(f"  {name:<40}{v:>6.1f} points")
    print("\nCurves: real fall, rule/Ironheart same scanner, rule/Ironheart new scanner")
    for fall, a, b in zip(FALLS, *curves, strict=True):
        print(f"  {fall:>5.1f}" + "".join(f"{100 * v:>8.1f}" for v in (*a, *b)))


if __name__ == "__main__":
    main()
