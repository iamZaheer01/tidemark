"""Split-conformal building blocks.

Everything here is distribution-free: the guarantees need the calibration and
test points to be exchangeable, and nothing about the shape of the noise.
"""

import math

import numpy as np


def _clean(values, name):
    values = np.asarray(values, dtype=float).ravel()
    if values.size == 0:
        raise ValueError(f"{name} is empty")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} contains NaN or infinite values")
    return values


def check_alpha(alpha):
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be between 0 and 1, got {alpha}")
    return float(alpha)


def upper_quantile(scores, alpha):
    """Smallest q such that a new exchangeable score exceeds q with probability <= alpha.

    Returns +inf when there are too few scores to support the promise. That is
    deliberate: with little data the honest bound is "anything is possible".
    """
    scores = np.sort(_clean(scores, "scores"))
    alpha = check_alpha(alpha)
    # Nudge guards against float error, e.g. 100 * (1 - 0.05) = 95.00000000000001.
    rank = math.ceil((scores.size + 1) * (1 - alpha) - 1e-9)
    return math.inf if rank > scores.size else float(scores[rank - 1])


def lower_quantile(scores, alpha):
    """Largest q such that a new exchangeable score falls below q with probability <= alpha."""
    return -upper_quantile(-_clean(scores, "scores"), alpha)


def drop_p_values(null_changes, changes):
    """p-value of each change against changes measured when nothing happened.

    Small values mean a fall this large is rare under pure measurement noise.
    """
    null = np.sort(_clean(null_changes, "null_changes"))
    changes = np.atleast_1d(np.asarray(changes, dtype=float))
    if not np.all(np.isfinite(changes)):
        raise ValueError("changes contains NaN or infinite values")
    return (1 + np.searchsorted(null, changes, side="right")) / (null.size + 1)


def min_calibration_size(alpha):
    """Fewest calibration patients that can give a finite one-sided bound."""
    return math.ceil(1 / check_alpha(alpha) - 1e-9) - 1
