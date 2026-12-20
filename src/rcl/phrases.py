import numpy as np
import pandas as pd
from scipy import stats

PLANT = "zqplant"
LINEAGE = {"alphatauri": "RB", "rb": "RB", "racing bulls": "RB", "visa cash app rb": "RB",
           "alfa romeo": "Sauber", "kick sauber": "Sauber", "sauber": "Sauber", "stake f1 team kick sauber": "Sauber"}


def team_lineage(team):
    """Team name with renamed entries merged into one lineage (ASSUMED name map)."""
    t = pd.Series(team).fillna("").astype(str)
    key = t.str.lower().str.strip()
    return key.map(LINEAGE).fillna(t).to_numpy()


def ngrams(tokens, nmax):
    """Distinct word n-grams, n = 1 to nmax, of one token list."""
    return {" ".join(tokens[i:i + n]) for n in range(1, nmax + 1) for i in range(len(tokens) - n + 1)}


def discovery_messages(msgs, windows, pits, lo, hi, tail_laps):
    """Lapped messages off lap 1 and the final tail_laps laps, with the stop event for pit laps in L+lo ... L+hi."""
    m = msgs[msgs["lap"].notna()].copy()
    m["driver_number"] = m["driver_number"].astype(int).astype(str)
    m["session_key"] = m["session_key"].astype("Int64")
    m["lap"] = m["lap"].astype(int)
    last = windows.groupby("session_key")["lap_number"].max().astype(int)
    m["last_lap"] = m["session_key"].map(last)
    m = m[(m["lap"] > 1) & (m["lap"] <= m["last_lap"] - tail_laps)].reset_index(drop=True)
    j = m[["source_id", "session_key", "driver_number", "lap"]].merge(
        pits[["session_key", "driver_number", "pit_lap"]], on=["session_key", "driver_number"], how="left")
    d = j["pit_lap"] - j["lap"]
    j["hit"] = ((d >= lo) & (d <= hi)).fillna(False).astype(bool)
    j["lead"] = d.where(j["hit"])
    ev = j.groupby("source_id").agg(event=("hit", "any"), lead=("lead", "min"))
    m = m.merge(ev, left_on="source_id", right_index=True, how="left")
    m["stratum"] = m["session_key"].astype(str) + "|" + m["driver_number"]
    return m


def explode_grams(m, grams, team_col):
    """One row per message and distinct n-gram: team, gram, stratum, event, lead."""
    e = m[["source_id", team_col, "stratum", "event", "lead"]].assign(gram=[sorted(g) for g in grams])
    return e.explode("gram").dropna(subset=["gram"]).rename(columns={team_col: "team"}).reset_index(drop=True)


def candidates(ex, min_msgs):
    """(team, gram) pairs in at least min_msgs messages; a gram inside a longer one with the same messages is dropped."""
    n = ex.groupby(["team", "gram"])["source_id"].nunique()
    keep = n[n >= min_msgs].index
    sub = ex.set_index(["team", "gram"]).loc[keep].reset_index()
    sig = sub.groupby(["team", "gram"])["source_id"].apply(lambda s: hash(tuple(sorted(s)))).rename("sig").reset_index()
    out = []
    for _, g in sig.groupby(["team", "sig"]):
        words = list(g["gram"])
        for w in words:
            if not any(w != o and f" {w} " in f" {o} " for o in words):
                out.append(g.loc[g["gram"] == w, ["team", "gram"]])
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["team", "gram"])


def stratum_totals(m, team_col):
    """Messages N_s and event messages K_s per stratum, with its team."""
    g = m.groupby("stratum").agg(N=("event", "size"), K=("event", "sum"), team=(team_col, "first"))
    return g.assign(K=g["K"].astype(int))


def _pmf(n_s, N_s, K_s):
    pmf = np.array([1.0])
    top, bottom = 1.0, 1.0
    for n, N, K in zip(n_s, N_s, K_s):
        lo, hi = max(0, n - (N - K)), min(n, K)
        p = stats.hypergeom.pmf(np.arange(0, hi + 1), N, K, n)
        p[:lo] = 0.0
        pmf = np.convolve(pmf, p)
        top *= p[hi]
        bottom *= p[lo]
    return pmf, top, bottom


def stratified_exact(n_s, x_s, N_s, K_s):
    """Exact upper tail P(O >= o), O a sum of independent hypergeometrics; also E0 and the smallest attainable p (Gart, 1970)."""
    pmf, pmin, _ = _pmf(n_s, N_s, K_s)
    o = int(np.sum(x_s))
    e0 = float(np.sum(np.asarray(n_s) * np.asarray(K_s) / np.asarray(N_s)))
    return float(min(1.0, pmf[o:].sum())), e0, float(pmin)


def stratified_exact_lower(n_s, x_s, N_s, K_s):
    """Exact lower tail P(O <= o) and its smallest attainable value."""
    pmf, _, pmin = _pmf(n_s, N_s, K_s)
    return float(min(1.0, pmf[:int(np.sum(x_s)) + 1].sum())), float(pmin)


def test_table(ex, cand, totals):
    """Exact test per candidate: n, O, E0, lift, p, smallest attainable p, median lead."""
    sub = ex.merge(cand, on=["team", "gram"])
    per = sub.groupby(["team", "gram", "stratum"]).agg(n=("event", "size"), x=("event", "sum")).reset_index()
    per = per.merge(totals[["N", "K"]], left_on="stratum", right_index=True)
    lead = sub[sub["event"]].groupby(["team", "gram"])["lead"].median()
    lead_q = sub[sub["event"]].groupby(["team", "gram"])["lead"].quantile([0.25, 0.75]).unstack()
    rows = []
    for (t, g), q in per.groupby(["team", "gram"], sort=True):
        p, e0, pmin = stratified_exact(q["n"].to_numpy(int), q["x"].to_numpy(int), q["N"].to_numpy(int),
                                       q["K"].to_numpy(int))
        pl, plmin = stratified_exact_lower(q["n"].to_numpy(int), q["x"].to_numpy(int), q["N"].to_numpy(int),
                                           q["K"].to_numpy(int))
        o = int(q["x"].sum())
        rows.append({"team": t, "gram": g, "n": int(q["n"].sum()), "O": o, "E0": e0,
                     "lift": o / e0 if e0 else np.nan, "p": p, "p_min": pmin, "p_lower": pl, "p_lower_min": plmin,
                     "lead": lead.get((t, g), np.nan),
                     "lead_q25": lead_q[0.25].get((t, g), np.nan) if len(lead_q) else np.nan,
                     "lead_q75": lead_q[0.75].get((t, g), np.nan) if len(lead_q) else np.nan})
    return pd.DataFrame(rows)


def garwood(o, conf=0.90):
    """Exact Poisson interval for a count o (Garwood, 1936)."""
    a = (1 - conf) / 2
    lo = 0.0 if o == 0 else stats.chi2.ppf(a, 2 * o) / 2
    return lo, stats.chi2.ppf(1 - a, 2 * o + 2) / 2


def bh(p, q):
    """Benjamini-Hochberg rejections and adjusted p-values (Benjamini & Hochberg, 1995)."""
    p = np.asarray(p, float)
    m = len(p)
    if m == 0:
        return np.zeros(0, bool), np.zeros(0)
    order = np.argsort(p)
    ranked = p[order] * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(adj, 1.0)
    return out <= q, out


def tarone_bh(p, pmin, q):
    """Tarone screen on the smallest attainable p-values, then BH on the screened tests (Tarone, 1990; Gilbert, 2005)."""
    p = np.asarray(p, float)
    pmin = np.asarray(pmin, float)
    m = len(p)
    ks = np.arange(1, m + 1)
    mk = np.searchsorted(np.sort(pmin), q / ks, side="right")
    k = int(ks[np.argmax(mk <= ks)]) if m else 1
    keep = pmin <= q / max(k, 1)
    rej = np.zeros(m, bool)
    adj = np.ones(m)
    if keep.any():
        r, a = bh(p[keep], q)
        rej[keep] = r
        adj[keep] = a
    return rej, adj, int(keep.sum())


def plant(m, team_col, team, n, h, rng):
    """Message ids that get the plant: round(h n) from the team's event messages, the rest from its others; h None draws at random."""
    t = m[m[team_col] == team]
    if h is None:
        return t["source_id"].sample(n=n, random_state=rng).tolist()
    k = int(round(h * n))
    ev, ne = t.loc[t["event"], "source_id"], t.loc[~t["event"], "source_id"]
    if k > len(ev) or n - k > len(ne):
        return []
    return ev.sample(n=k, random_state=rng).tolist() + ne.sample(n=n - k, random_state=rng).tolist()
