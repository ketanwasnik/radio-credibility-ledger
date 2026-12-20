import numpy as np
import pandas as pd
from scipy import stats

from rcl import ledger


def test_beta_summary_jeffreys():
    med, (lo, hi) = ledger.beta_summary(23, 38)
    assert np.isclose(med, stats.beta.median(23.5, 15.5)) and lo < 23 / 38 < hi


def test_correction_recovers_known_theta_without_noise():
    rng = np.random.default_rng(1)
    th = ledger.corrected_draws(8000, 10000, 3000, 10000, 0.8, 20000, rng)
    assert abs(np.median(th) - (0.8 - 0.2 * 0.3) / 0.8) < 0.01


def test_correction_identity_when_no_false_hits():
    rng = np.random.default_rng(2)
    th = ledger.corrected_draws(23, 38, 3, 8, 1.0, 5000, rng)
    r = rng.beta(23.5, 15.5, 5000)
    assert abs(np.median(th) - np.median(r)) < 0.02


def test_summarise_draws_outside_share():
    s = ledger.summarise_draws(np.array([-0.2, 0.5, 0.6, 1.3]))
    assert s["outside_01"] == 0.5 and 0 <= s["ci90"][0] and s["ci90"][1] <= 1


def test_eb_recovers_spread_and_flags_boundary():
    rng = np.random.default_rng(3)
    p = rng.beta(4, 6, 300)
    n = np.full(300, 40)
    y = rng.binomial(n, p)
    fit = ledger.eb_beta_binomial(y, n)
    assert fit["converged"] and not fit["boundary"]
    assert abs(fit["mu"] - 0.4) < 0.03 and 5 < fit["s"] < 20
    y0 = rng.binomial(n, 0.4)
    assert ledger.eb_beta_binomial(y0, n)["s"] > 100


def test_permutation_detects_difference_and_not_null():
    rng = np.random.default_rng(4)
    g = np.repeat(["A", "B"], 60)
    lab = np.r_[rng.random(60) < 0.9, rng.random(60) < 0.2]
    _, p = ledger.permutation_homogeneity(g, lab, 999, rng)
    assert p < 0.01
    _, p0 = ledger.permutation_homogeneity(g, rng.random(120) < 0.5, 999, rng)
    assert p0 > 0.01


def test_power_prior_limits():
    m0, _ = ledger.power_prior(23, 38, 1, 1, 0.0)
    m1, _ = ledger.power_prior(23, 38, 1, 1, 1.0)
    assert np.isclose(m0, stats.beta.median(1.5, 0.5)) and np.isclose(m1, stats.beta.median(24.5, 15.5))


def test_recovery_runs_and_is_roughly_calibrated():
    rng = np.random.default_rng(5)
    r = ledger.recovery(0.6, 38, 0.839, 0.375, 8, 300, 1000, rng)
    assert abs(r["bias_median"]) < 0.08 and 0.75 < r["coverage"] <= 1.0
