import numpy as np
import pandas as pd
from scipy import optimize, special, stats


def beta_summary(y, n, prior=0.5, q=(0.05, 0.95)):
    """Median and interval of the Beta(prior + y, prior + n - y) posterior of a proportion (Jeffreys at prior 0.5)."""
    a, b = prior + y, prior + n - y
    return float(stats.beta.median(a, b)), [float(v) for v in stats.beta.ppf(q, a, b)]


def corrected_draws(y, n, yb, nb, q, draws, rng, prior=0.5):
    """Draws of theta = (r - (1 - q) b) / q, r and b from their Beta posteriors (Rogan & Gladen, 1978)."""
    r = rng.beta(prior + y, prior + n - y, draws)
    b = rng.beta(prior + yb, prior + nb - yb, draws)
    return (r - (1 - q) * b) / q


def summarise_draws(th, q=(0.05, 0.95)):
    """Median, interval and share outside [0, 1] of theta draws; median and interval taken after clipping to [0, 1]."""
    c = np.clip(th, 0, 1)
    return {"median": float(np.median(c)), "ci90": [float(v) for v in np.quantile(c, q)],
            "outside_01": float(np.mean((th < 0) | (th > 1)))}


def _negll(params, y, n):
    mu = special.expit(params[0])
    s = np.exp(params[1])
    a, b = mu * s, (1 - mu) * s
    return -float(np.sum(special.betaln(y + a, n - y + b) - special.betaln(a, b)))


def eb_beta_binomial(y, n, log_s_bounds=(-2.0, 9.0)):
    """Empirical-Bayes (alpha, beta) by the beta-binomial marginal likelihood (Casella, 1985); boundary flag when the spread is not identified."""
    y = np.asarray(y, float)
    n = np.asarray(n, float)
    m0 = (y.sum() + 0.5) / (n.sum() + 1.0)
    best = None
    for s0 in (0.0, 2.0, 5.0):
        res = optimize.minimize(_negll, x0=[special.logit(m0), s0], args=(y, n), method="L-BFGS-B",
                                bounds=[(-8, 8), log_s_bounds])
        if best is None or res.fun < best.fun:
            best = res
    mu, s = special.expit(best.x[0]), float(np.exp(best.x[1]))
    return {"alpha": float(mu * s), "beta": float((1 - mu) * s), "mu": float(mu), "s": s,
            "boundary": bool(best.x[1] >= log_s_bounds[1] - 1e-3), "converged": bool(best.success),
            "negll": float(best.fun)}


def chi2_table(groups, labels):
    t = pd.crosstab(groups, labels).to_numpy(float)
    e = t.sum(1, keepdims=True) * t.sum(0, keepdims=True) / t.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(np.nansum(np.where(e > 0, (t - e) ** 2 / e, 0.0)))


def permutation_homogeneity(groups, labels, reps, rng):
    """Monte Carlo permutation p-value of the chi-square statistic for equal shares across groups."""
    groups = np.asarray(groups)
    labels = np.asarray(labels)
    obs = chi2_table(groups, labels)
    hits = sum(chi2_table(groups, rng.permutation(labels)) >= obs - 1e-12 for _ in range(reps))
    return obs, (hits + 1) / (reps + 1)


def power_prior(yh, nh, y, n, a0, prior=0.5):
    """Median and 90% interval of Beta(prior + a0 yh + y, prior + a0 (nh - yh) + n - y) (Ibrahim & Chen, 2000)."""
    a, b = prior + a0 * yh + y, prior + a0 * (nh - yh) + n - y
    return float(stats.beta.median(a, b)), [float(v) for v in stats.beta.ppf([0.05, 0.95], a, b)]


def recovery(theta, n, q, b, nb, reps, draws, rng):
    """Simulated recovery of theta by the correction at the given sizes: bias of the median and 90% coverage."""
    med, cover = np.empty(reps), np.empty(reps, bool)
    for k in range(reps):
        real = rng.random(n) < q
        hit = np.where(real, rng.random(n) < theta, rng.random(n) < b)
        yb = int(rng.binomial(nb, b))
        s = summarise_draws(corrected_draws(int(hit.sum()), n, yb, nb, q, draws, rng))
        med[k] = s["median"]
        cover[k] = s["ci90"][0] <= theta <= s["ci90"][1]
    return {"theta": theta, "bias_median": float(np.mean(med) - theta), "coverage": float(cover.mean()),
            "median_q05": float(np.quantile(med, 0.05)), "median_q50": float(np.median(med)),
            "median_q95": float(np.quantile(med, 0.95))}
