"""The smallest drop a model can be trusted to notice."""

import numpy as np

from .conformal import check_alpha, lower_quantile


def detection_rate(null_changes, drop, response=1.0, alpha=0.05):
    """Chance that a true fall of `drop` points is flagged at false-alarm rate alpha.

    null_changes  model-reported change on repeat scans where nothing changed
    response      points the model moves per point of real change. Models that pull
                  every prediction towards normal have a response below 1.
    """
    null = np.asarray(null_changes, dtype=float)
    threshold = lower_quantile(null, alpha)
    drop = np.atleast_1d(np.asarray(drop, dtype=float))
    ordered = np.sort(null)
    return np.searchsorted(ordered, threshold + response * drop, side="left") / null.size


def smallest_trustworthy_drop(null_changes, response=1.0, alpha=0.05, power=0.8):
    """Smallest true fall caught at least `power` of the time.

    Returns inf when no fall qualifies: too few repeat scans to set a threshold,
    or a model that does not respond to change at all.
    """
    null = np.sort(np.asarray(null_changes, dtype=float).ravel())
    threshold = lower_quantile(null, alpha)
    check_alpha(power)
    if not np.isfinite(threshold) or response <= 0:
        return np.inf
    # A fall of d is caught when noise + (-response * d) is below the threshold.
    # So d must carry the `power` quantile of the noise past it.
    needed = null[int(np.ceil(power * null.size - 1e-9)) - 1]
    return float(max(0.0, (needed - threshold) / response))


def bootstrap_interval(null_changes, response=1.0, alpha=0.05, power=0.8, repeats=2000, level=0.95, seed=0):
    """Percentile interval for the smallest trustworthy drop, resampling patients."""
    null = np.asarray(null_changes, dtype=float).ravel()
    rng = np.random.default_rng(seed)
    draws = [smallest_trustworthy_drop(rng.choice(null, null.size), response, alpha, power) for _ in range(repeats)]
    tail = (1 - level) / 2
    # "lower"/"higher" avoid interpolating between a finite value and inf.
    return (
        float(np.quantile(draws, tail, method="lower")),
        float(np.quantile(draws, 1 - tail, method="higher")),
    )
