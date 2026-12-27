import math

import numpy as np
import pytest

from ironheart import (
    CANT_TELL,
    DROP,
    NO_DROP,
    ChangeDetector,
    bootstrap_interval,
    detection_rate,
    drop_p_values,
    lower_quantile,
    min_calibration_size,
    smallest_trustworthy_drop,
    upper_quantile,
)
from ironheart.simulate import World, simulate_pairs

# --- quantiles ---------------------------------------------------------------


def test_quantiles_match_hand_calculation():
    # 19 scores at alpha 0.05: rank ceil(20 * 0.95) = 19, the largest one.
    scores = np.arange(1, 20)
    assert upper_quantile(scores, 0.05) == 19
    assert lower_quantile(scores, 0.05) == 1
    # 99 scores: rank 95, not the 96 that float error in 100 * 0.95 could give.
    assert upper_quantile(np.arange(1, 100), 0.05) == 95


def test_too_little_data_gives_an_infinite_bound():
    assert min_calibration_size(0.05) == 19
    assert upper_quantile(np.zeros(18), 0.05) == math.inf
    assert lower_quantile(np.zeros(18), 0.05) == -math.inf


@pytest.mark.parametrize("n", [19, 50, 137])
def test_quantile_error_rate_is_capped_and_tight(n):
    rng = np.random.default_rng(n)
    # Skewed on purpose: the promise must not rely on a bell curve.
    draws = rng.exponential(size=(20_000, n + 1))
    miss = np.mean([row[-1] > upper_quantile(row[:-1], 0.1) for row in draws])
    exact = 1 - math.ceil((n + 1) * 0.9) / (n + 1)
    assert miss == pytest.approx(exact, abs=0.008)
    assert exact <= 0.1


def test_p_values_are_valid_under_noise_and_small_for_big_falls():
    rng = np.random.default_rng(0)
    p = np.concatenate([drop_p_values(rng.normal(size=99), rng.normal(size=5)) for _ in range(4000)])
    for a in (0.01, 0.05, 0.2):
        assert np.mean(p <= a) == pytest.approx(a, abs=0.01)
    assert drop_p_values(rng.normal(size=99), -50)[0] == 0.01


@pytest.mark.parametrize("bad", [[], [1.0, np.nan], [np.inf]])
def test_bad_scores_are_rejected(bad):
    with pytest.raises(ValueError):
        upper_quantile(bad, 0.05)


@pytest.mark.parametrize("alpha", [0, 1, -0.1, 5])
def test_bad_alpha_is_rejected(alpha):
    with pytest.raises(ValueError):
        ChangeDetector(false_alarm=alpha)


# --- detector ----------------------------------------------------------------


def error_rates(world, groups, trials=300, n_cal=400, n_test=1000):
    """Both mistakes, among the patients each promise is about, by scanner group."""
    wrong = {(kind, g): [] for kind in ("false alarm", "missed drop") for g in ("same scanner", "new scanner")}
    for t in range(trials):
        cal, test = simulate_pairs(n_cal, world, seed=2 * t), simulate_pairs(n_test, world, seed=2 * t + 1)
        g = (lambda d: d["scanner_group"].to_numpy()) if groups else (lambda d: None)
        det = ChangeDetector(0.1, 0.1).fit(cal["ef_pred_change"], cal["ef_true_change"], g(cal))
        call = det.decide(test["ef_pred_change"], g(test))
        read = test["ef_true_change"].to_numpy()
        for name in ("same scanner", "new scanner"):
            here = (test["scanner_group"] == name).to_numpy()
            wrong["false alarm", name].append(np.mean(call[here & (np.abs(read) < 5)] == DROP))
            wrong["missed drop", name].append(np.mean(call[here & (read <= -10)] == NO_DROP))
    return {k: np.mean(v) for k, v in wrong.items()}


def test_both_mistakes_stay_under_the_cap_for_every_scanner_group():
    rates = error_rates(World(drop_rate=0.3, scanner_sd=6), groups=True)
    assert max(rates.values()) <= 0.107  # 0.10 plus simulation error


def test_pooling_scanners_breaks_the_promise():
    rates = error_rates(World(drop_rate=0.3, scanner_sd=6), groups=False)
    assert rates["false alarm", "new scanner"] > 0.15


def test_clear_cases_get_the_obvious_answer():
    rng = np.random.default_rng(1)
    change = rng.uniform(-30, 10, 400)
    det = ChangeDetector().fit(change + rng.normal(0, 0.5, 400), change)
    assert det.decide([-20, 0]).tolist() == [DROP, NO_DROP]


def test_useless_model_rarely_commits():
    rng = np.random.default_rng(1)
    det = ChangeDetector().fit(rng.normal(size=4000), rng.normal(-5, 8, 4000))
    assert np.mean(det.decide(rng.normal(size=4000)) == CANT_TELL) > 0.8


def test_small_or_unseen_group_cannot_be_judged():
    rng = np.random.default_rng(1)
    change = rng.uniform(-30, 10, 210)
    groups = np.array(["same"] * 200 + ["new"] * 10)
    det = ChangeDetector().fit(change, change, groups)
    assert det.decide([-25] * 3, ["same", "new", "never seen"]).tolist() == [DROP, CANT_TELL, CANT_TELL]


def test_without_big_falls_nobody_is_cleared():
    det = ChangeDetector().fit(np.linspace(-4, 4, 100), np.linspace(-4, 4, 100))
    assert det.sizes_ == {"all": (100, 0)}
    assert det.decide([-20, 0, 20]).tolist() == [DROP, CANT_TELL, CANT_TELL]


def test_answer_does_not_depend_on_the_models_scale():
    d = simulate_pairs(500, seed=3)
    x, y = d["ef_pred_change"].to_numpy(), d["ef_true_change"]
    plain, shrunk = ChangeDetector().fit(x, y), ChangeDetector().fit(0.5 * x, y)
    assert (plain.decide(x) == shrunk.decide(0.5 * x)).all()


def test_detector_rejects_misuse():
    det = ChangeDetector()
    with pytest.raises(RuntimeError):
        det.decide([-5])
    with pytest.raises(ValueError):
        det.fit([1, 2, 3], [1, 2])
    with pytest.raises(ValueError):
        det.fit([], [])
    with pytest.raises(ValueError):
        det.fit([1.0, np.nan], [1, 2])
    with pytest.raises(ValueError):
        ChangeDetector(stable_within=12, concern=10)


# --- power -------------------------------------------------------------------


def test_smallest_drop_matches_normal_theory():
    noise = np.random.default_rng(0).normal(0, 4.5, 200_000)
    expected = (1.6449 + 0.8416) * 4.5
    assert smallest_trustworthy_drop(noise) == pytest.approx(expected, rel=0.01)
    assert smallest_trustworthy_drop(noise, response=0.5) == pytest.approx(2 * expected, rel=0.01)


def test_smallest_drop_agrees_with_detection_rate():
    noise = np.random.default_rng(3).standard_t(4, 500) * 3
    drop = smallest_trustworthy_drop(noise, response=0.7)
    assert detection_rate(noise, drop + 1e-6, 0.7)[0] >= 0.8
    assert detection_rate(noise, drop - 0.2, 0.7)[0] < 0.8


def test_no_drop_is_trustworthy_without_data_or_response():
    assert smallest_trustworthy_drop(np.zeros(10)) == math.inf
    assert smallest_trustworthy_drop(np.random.default_rng(0).normal(size=500), response=0) == math.inf


def test_bootstrap_interval_contains_the_estimate():
    noise = np.random.default_rng(4).normal(0, 4.5, 150)
    low, high = bootstrap_interval(noise, repeats=300)
    assert low < smallest_trustworthy_drop(noise) < high
