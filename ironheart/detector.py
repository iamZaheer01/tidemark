"""Decide whether the change between two scans is a real drop.

The detector learns two cut-offs on the change a model reports (after minus
before, in ejection fraction points):

    below the drop cut-off   ->  "drop"        stable patients rarely fall this far
    above the clear cut-off  ->  "no drop"     patients with a big fall rarely look this good
    neither, or both         ->  "can't tell"  the scans do not settle it, so rescan

Each cut-off is set on its own kind of patient (label-conditional conformal
prediction). So the promises are about the two mistakes that matter:

    of patients who are stable, at most `false_alarm` are called a drop
    of patients with a big fall, at most `missed_drop` are cleared

Nothing is promised about falls between `stable_within` and `concern`.
"""

from dataclasses import dataclass, field

import numpy as np

from .conformal import check_alpha, lower_quantile, upper_quantile

DROP = "drop"
NO_DROP = "no drop"
CANT_TELL = "can't tell"


@dataclass
class ChangeDetector:
    """Conformal three-way decision on EF change, in EF percentage points.

    false_alarm    cap on stable patients called a drop
    missed_drop    cap on patients with a big fall who are cleared
    concern        size of a big fall (10 points is the usual cardio-oncology threshold)
    stable_within  reference changes smaller than this count as stable
    """

    false_alarm: float = 0.05
    missed_drop: float = 0.10
    concern: float = 10.0
    stable_within: float = 5.0
    cutoffs_: dict = field(default_factory=dict, init=False)
    sizes_: dict = field(default_factory=dict, init=False)

    def __post_init__(self):
        check_alpha(self.false_alarm)
        check_alpha(self.missed_drop)
        if not 0 < self.stable_within <= self.concern:
            raise ValueError("need 0 < stable_within <= concern")

    def fit(self, predicted_change, true_change, groups=None):
        """Set the cut-offs from pairs whose change was also read by a human.

        Pass ONE pair per patient. Several pairs from one patient are not
        independent, and would make the promises look safer than they are.

        groups  optional label per pair, such as "same scanner" / "new scanner".
                Each group then gets its own cut-offs and its own promise, instead
                of one that only holds for the average patient.

        A group with too few patients of one kind gets an infinite cut-off, so that
        answer is never given for it. `sizes_` holds (stable, big fall) counts.
        """
        x, y = _paired(predicted_change, true_change)
        groups = _groups(groups, x.size)
        stable, fell = np.abs(y) < self.stable_within, y <= -self.concern
        self.cutoffs_, self.sizes_ = {}, {}
        for g in dict.fromkeys(groups):
            here = groups == g
            a, b = x[here & stable], x[here & fell]
            self.sizes_[g] = (int(a.size), int(b.size))
            self.cutoffs_[g] = (
                lower_quantile(a, self.false_alarm) if a.size else -np.inf,
                upper_quantile(b, self.missed_drop) if b.size else np.inf,
            )
        return self

    def decide(self, predicted_change, groups=None):
        """Return "drop", "no drop" or "can't tell" for each pair."""
        if not self.cutoffs_:
            raise RuntimeError("call fit() before asking for a decision")
        x = np.atleast_1d(np.asarray(predicted_change, dtype=float))
        if not np.all(np.isfinite(x)):
            raise ValueError("predicted_change contains NaN or infinite values")
        # A group never seen in calibration has no evidence behind it.
        cuts = np.array([self.cutoffs_.get(g, (-np.inf, np.inf)) for g in _groups(groups, x.size)])
        looks_dropped, looks_clear = x < cuts[:, 0], x > cuts[:, 1]
        return np.select([looks_dropped & ~looks_clear, looks_clear & ~looks_dropped], [DROP, NO_DROP], CANT_TELL)


def _paired(a, b):
    a, b = np.asarray(a, dtype=float).ravel(), np.asarray(b, dtype=float).ravel()
    if a.size != b.size:
        raise ValueError(f"predicted_change has {a.size} values but true_change has {b.size}")
    if a.size == 0 or not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("changes must not be empty, NaN or infinite")
    return a, b


def _groups(groups, n):
    if groups is None:
        return np.full(n, "all", dtype=object)
    groups = np.atleast_1d(np.asarray(groups, dtype=object)).ravel()
    if groups.size != n:
        raise ValueError(f"expected {n} group labels, got {groups.size}")
    return groups
