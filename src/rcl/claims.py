import numpy as np
import pandas as pd


def allocate_caps(sizes, caps, overflow):
    """Per-stratum sample sizes: min(size, cap); unused budget moves one clip at a time, round-robin, to the overflow strata with clips left."""
    n = {h: min(int(sizes.get(h, 0)), int(c)) for h, c in caps.items()}
    left = int(sum(caps.values())) - sum(n.values())
    while left > 0:
        moved = False
        for h in overflow:
            if left and n[h] < int(sizes.get(h, 0)):
                n[h] += 1
                left -= 1
                moved = True
        if not moved:
            break
    return n


def allocate_floor_prop(sizes, total, floor, order):
    """Per-stratum sample sizes: min(size, floor) each, the rest proportional to remaining size (largest remainder, ties in stratum order)."""
    n = {h: min(int(sizes.get(h, 0)), floor) for h in order}
    spare = {h: int(sizes.get(h, 0)) - n[h] for h in order}
    rest = min(total - sum(n.values()), sum(spare.values()))
    if rest <= 0:
        return n
    tot = sum(spare.values())
    quota = {h: rest * spare[h] / tot for h in order}
    add = {h: int(np.floor(quota[h])) for h in order}
    rank = sorted(order, key=lambda h: (-(quota[h] - add[h]), order.index(h)))
    for h in rank[:rest - sum(add.values())]:
        add[h] += 1
    return {h: n[h] + add[h] for h in order}


def stratum_ranks(pool, key, seed):
    """Random rank of each clip within its stratum, independent of input row order."""
    p = pool.sort_values("source_id").reset_index(drop=True)
    p = p.assign(_u=np.random.default_rng(seed).random(len(p)))
    p["rank"] = p.groupby(key)["_u"].rank(method="first").astype(int) - 1
    return p.drop(columns="_u")


def take(ranked, key, start, size):
    """Clips whose within-stratum rank lies in [start[h], start[h] + size[h])."""
    lo = ranked[key].map(start).fillna(0)
    hi = lo + ranked[key].map(size).fillna(0)
    return ranked[(ranked["rank"] >= lo) & (ranked["rank"] < hi)].reset_index(drop=True)


def _sums(df, cat, w):
    x = df[f"pred_{cat}"].to_numpy(bool)
    y = df[f"true_{cat}"].to_numpy(bool)
    return float((w * (x & y)).sum()), float((w * x).sum()), float((w * y).sum())


def stratum_weights(df, key="stratum"):
    """Weight N_h / n_h per labelled clip, n_h counting the intelligible labelled clips of the stratum (Cochran, 1977, ch. 5)."""
    n = df.groupby(key)[key].transform("size")
    return (df["N_h"] / n).to_numpy(float)


def precision_recall(df, cat, key="stratum"):
    """Stratified ratio estimates of precision and recall of the lexicon for one category (Sarndal et al., 1992, sec. 5.7)."""
    tp, pp, ap = _sums(df, cat, stratum_weights(df, key))
    return (tp / pp if pp else float("nan")), (tp / ap if ap else float("nan"))


def bootstrap_pr(df, cat, n_boot, seed, key="stratum", q=(0.05, 0.95)):
    """Percentile intervals of precision and recall; clips resampled within strata, census strata held fixed (Efron & Tibshirani, 1993, ch. 6)."""
    rng = np.random.default_rng(seed)
    parts = []
    for _, g in df.groupby(key, sort=True):
        x = g[f"pred_{cat}"].to_numpy(bool)
        y = g[f"true_{cat}"].to_numpy(bool)
        w = float(g["N_h"].iloc[0]) / len(g)
        parts.append((x & y, x, y, w, bool(g["census"].iloc[0])))
    tp = np.zeros(n_boot)
    pp = np.zeros(n_boot)
    ap = np.zeros(n_boot)
    for xy, x, y, w, census in parts:
        if census:
            tp += w * xy.sum()
            pp += w * x.sum()
            ap += w * y.sum()
            continue
        idx = rng.integers(0, len(x), size=(n_boot, len(x)))
        tp += w * xy[idx].sum(axis=1)
        pp += w * x[idx].sum(axis=1)
        ap += w * y[idx].sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        prec = tp / pp
        rec = tp / ap
    return (tuple(float(v) for v in np.nanquantile(prec, q)) if np.isfinite(prec).any() else (np.nan, np.nan),
            tuple(float(v) for v in np.nanquantile(rec, q)) if np.isfinite(rec).any() else (np.nan, np.nan))


def weighted_confusion(df, cat, key="stratum"):
    """Estimated pool counts of TP, FP, FN, TN for one category (stratified expansion estimator)."""
    w = stratum_weights(df, key)
    x = df[f"pred_{cat}"].to_numpy(bool)
    y = df[f"true_{cat}"].to_numpy(bool)
    return {"tp": float(w[x & y].sum()), "fp": float(w[x & ~y].sum()),
            "fn": float(w[~x & y].sum()), "tn": float(w[~x & ~y].sum())}


def claim_share_in(df, cats, mask, key="stratum"):
    """Weighted share of true clip-category claims that lie in the rows selected by mask."""
    w = stratum_weights(df, key)
    y = df[[f"true_{c}" for c in cats]].to_numpy(bool).sum(axis=1)
    tot = float((w * y).sum())
    return float((w * y)[np.asarray(mask, bool)].sum()) / tot if tot else float("nan")


def speaker_counts(labels, cats, choices=("driver", "engineer", "both", "unclear")):
    """Counts of who said each ticked category, from the labeller's 'CAT:speaker;...' field."""
    out = {c: {s: 0 for s in choices} for c in cats}
    for field in labels["speakers"].fillna("").astype(str):
        for part in field.split(";"):
            if ":" in part:
                c, s = part.split(":", 1)
                if c in out and s in out[c]:
                    out[c][s] += 1
    return out
