"""Simulated patients, for testing a decision rule where the truth is known.

Nothing here is medical evidence. The simulator exists because no real dataset
says what a heart was truly doing, so it is the only place where false alarms
can be counted exactly. Defaults marked "published" come from the literature;
those marked "assumed" are guesses, and the study varies them.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class World:
    normal_ef: float = 57.0  # published: mean EF of a cardiotoxicity clinic (Dowsing 2026)
    ef_sd: float = 7.0  # published: same cohort
    drop_rate: float = 0.15  # assumed: share of patients with a real fall
    drop_low: float = 5.0  # assumed: real falls are spread evenly from here...
    drop_high: float = 25.0  # assumed: ...to here
    wobble_sd: float = 1.5  # assumed: harmless change between visits
    response: float = 0.67  # approximates the published proportional bias of about -0.33 (Kabra 2026)
    visit_sd: float = 3.2  # published: same-day repeat difference of 3.6 points (Dowsing 2026)
    clip_sd: float = 1.5  # assumed: extra noise between clips in one visit
    reference_sd: float = 3.0  # assumed: noise in the human reading used as truth
    new_scanner_rate: float = 0.3  # assumed: follow-ups done on a different machine
    scanner_sd: float = 3.0  # assumed: offset between machines


def simulate_pairs(n, world=None, seed=0):
    """Draw n patients, each with a first scan and a follow-up.

    real_change is the hidden truth. ef_true_change is what a human reader would
    have reported, which is all a real dataset can offer. clip_change compares two
    clips from the SAME visit, a tempting but misleading stand-in for noise.
    """
    w = world or World()
    rng = np.random.default_rng(seed)

    first = np.clip(rng.normal(w.normal_ef, w.ef_sd, n), 20, 80)
    is_drop = rng.random(n) < w.drop_rate
    fall = np.where(is_drop, rng.uniform(w.drop_low, w.drop_high, n), 0.0)
    second = np.clip(first + rng.normal(0, w.wobble_sd, n) - fall, 5, 85)

    new_scanner = rng.random(n) < w.new_scanner_rate
    offset = np.where(new_scanner, rng.normal(0, w.scanner_sd, n) - rng.normal(0, w.scanner_sd, n), 0.0)

    def read(ef):
        """Two clips from one visit: they share the visit's noise."""
        visit = w.normal_ef + w.response * (ef - w.normal_ef) + rng.normal(0, w.visit_sd, n)
        return visit + rng.normal(0, w.clip_sd, n), visit + rng.normal(0, w.clip_sd, n)

    first_a, first_b = read(first)
    second_a, second_b = read(second)
    return pd.DataFrame(
        {
            "patient_id": np.arange(n),
            "is_drop": is_drop,
            "real_change": second - first,
            "ef_true_change": second - first + rng.normal(0, w.reference_sd, n) - rng.normal(0, w.reference_sd, n),
            "ef_pred_change": (second_a + second_b) / 2 + offset - (first_a + first_b) / 2,
            "clip_change": first_b - first_a,
            "scanner_group": np.where(new_scanner, "new scanner", "same scanner"),
        }
    )
