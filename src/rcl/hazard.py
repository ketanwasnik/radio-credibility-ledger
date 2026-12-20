import numpy as np
import pandas as pd
import statsmodels.api as sm

from rcl import lexicon, phrases

TAIL_LAPS = 3  # ASSUMED: final laps excluded, as in the outcome rules
GAP_CAP_S = 60.0  # ASSUMED: gap to the car behind is capped here
GAP_CLIP_S = 30.0  # ASSUMED: gap minus pit loss clipped to +/- this
SHRINK_LAPS = 20.0  # ASSUMED: weight of the race's broadcast density in the driver base rate
RATE_FLOOR = 0.01  # ASSUMED: added before the log of the base rate
TEXT_LAPS = 3  # ASSUMED: lexicon and phrase flags look back this many laps
BASE_GAP = 3  # ASSUMED: the driver base rate counts laps 2 to L - 3
SPLINE_Q = (0.05, 0.275, 0.5, 0.725, 0.95)  # DERIVED: five knots at Harrell's quantiles, 4 df
PIT_LOSS_FIRST_S = 23.0  # ASSUMED: pit loss for a race with no earlier stop in the data
MAX_ABS_BETA = 15.0  # ASSUMED: larger non-spline coefficients are reported as possible separation
DRY = ("SOFT", "MEDIUM", "HARD")
WET = ("INTERMEDIATE", "WET")
COMPOUNDS = ("SOFT", "HARD", "INTERMEDIATE", "WET", "UNKNOWN")  # MEDIUM is the reference
KEYS = ["session_key", "driver_number"]
TRAFFIC = ["m1", "m2", "log_rate", "no_cov"]
TEXT = ["pit_any", "stay_out", "phrase"]


def _us(s):
    return pd.to_datetime(s, utc=True).dt.as_unit("us").astype("int64").to_numpy()


def _keys(df):
    out = df.copy()
    out["session_key"] = out["session_key"].astype("Int64")
    out["driver_number"] = out["driver_number"].astype(int).astype(str)
    if "lap_number" in out.columns:
        out = out.dropna(subset=["lap_number"])
        out["lap_number"] = out["lap_number"].astype("int64")
    return out


def risk_set(windows, status, stop_tab, tail_laps=TAIL_LAPS):
    """Driver-laps at risk (lap 2 to last run - tail, no red flag or pit closure) with the stop outcome."""
    w = _keys(windows).dropna(subset=["t_start"])
    last = w.groupby("session_key")["lap_number"].max()
    w = w[(w["lap_number"] >= 2) & (w["lap_number"] <= w["session_key"].map(last) - tail_laps)]
    st = _keys(status)[KEYS + ["lap_number", "sc", "vsc", "red", "pit_closed"]]
    w = w.merge(st, on=KEYS + ["lap_number"], how="left")
    for c in ("sc", "vsc", "red", "pit_closed"):
        w[c] = w[c].fillna(False).astype(bool)
    w = w[~w["red"] & ~w["pit_closed"]].drop(columns=["red", "pit_closed"])
    s = _keys(stop_tab)
    s = s[s["is_stop"]]
    pen = s["penalty_stop"] if "penalty_stop" in s.columns else False
    s = s.assign(y=1, penalty_stop=pen).groupby(KEYS + ["pit_lap"], as_index=False).agg(
        y=("y", "max"), penalty_stop=("penalty_stop", "max"))
    w = w.merge(s.rename(columns={"pit_lap": "lap_number"}), on=KEYS + ["lap_number"], how="left")
    w["y"] = w["y"].fillna(0).astype(int)
    w["penalty_stop"] = w["penalty_stop"].fillna(False).astype(bool)
    w["last_lap"] = w["session_key"].map(last).astype(int)
    return w.sort_values(KEYS + ["lap_number"]).reset_index(drop=True)


def tyre_state(rows, stints):
    """Compound, tyre age and compound-rule state on each row, from the stint covering the lap."""
    s = _keys(stints).dropna(subset=["lap_start"])
    s = s.sort_values(KEYS + ["stint_number"]).reset_index(drop=True)
    s["lap_start"] = s["lap_start"].astype(int)
    comp = s["compound"].fillna("UNKNOWN").astype(str).str.upper()
    s["compound"] = comp.where(comp.isin(DRY + WET), "UNKNOWN")
    s["wet_used"] = s["compound"].isin(WET).astype(int).groupby([s[k] for k in KEYS]).cummax().astype(bool)
    first = ~s.duplicated(KEYS + ["compound"]) & s["compound"].isin(DRY)
    s["dry_specs"] = first.astype(int).groupby([s[k] for k in KEYS]).cumsum()
    s["age0"] = pd.to_numeric(s["tyre_age_at_start"], errors="coerce").fillna(0.0)
    s = s.drop_duplicates(KEYS + ["lap_start"], keep="last")
    r = rows.assign(_i=np.arange(len(rows)))
    m = pd.merge_asof(r.sort_values("lap_number"), s[KEYS + ["lap_start", "compound", "age0", "wet_used", "dry_specs"]]
                      .sort_values("lap_start"), left_on="lap_number", right_on="lap_start", by=KEYS,
                      direction="backward").sort_values("_i")
    out = rows.copy()
    out["has_stint"] = m["lap_start"].notna().to_numpy()
    out["compound"] = m["compound"].fillna("UNKNOWN").to_numpy()
    out["tyre_age"] = (m["age0"] + m["lap_number"] - m["lap_start"]).to_numpy(dtype=float)
    out["rule_unmet"] = ((m["dry_specs"].fillna(0) < 2) & ~m["wet_used"].fillna(False).astype(bool)).to_numpy()
    return out


def gap_behind(windows, cap=GAP_CAP_S):
    """Seconds from each driver's crossing that starts a lap to the next crossing starting the same lap, capped."""
    w = _keys(windows).dropna(subset=["t_start"]).sort_values(["session_key", "lap_number", "t_start"])
    nxt = w.groupby(["session_key", "lap_number"])["t_start"].shift(-1)
    gap = (nxt - w["t_start"]).dt.total_seconds()
    w["gap_behind"] = gap.fillna(cap).clip(upper=cap)
    w["gap_capped"] = gap.isna() | (gap >= cap)
    return w[KEYS + ["lap_number", "gap_behind", "gap_capped"]]


def pit_loss(stop_tab, sessions):
    """Pit loss per session: median pit-lane time of stops at the same circuit in earlier races, else of all earlier stops."""
    ss = sessions[["session_key", "circuit_key", "date_start"]].copy()
    ss["session_key"] = ss["session_key"].astype("Int64")
    s = _keys(stop_tab)
    s = s[s["is_stop"] & s["lane_duration"].notna()].merge(ss, on="session_key")
    out = {}
    for _, r in ss.iterrows():
        early = s[s["date_start"] < r["date_start"]]
        same = early[early["circuit_key"] == r["circuit_key"]]
        if len(same):
            out[r["session_key"]], src = float(same["lane_duration"].median()), "circuit"
        elif len(early):
            out[r["session_key"]], src = float(early["lane_duration"].median()), "all_earlier"
        else:
            out[r["session_key"]], src = PIT_LOSS_FIRST_S, "assumed"
        out[(r["session_key"], "src")] = src
    return pd.DataFrame({"session_key": ss["session_key"],
                         "pit_loss": [out[k] for k in ss["session_key"]],
                         "pit_loss_src": [out[(k, "src")] for k in ss["session_key"]]})


def rain_at_start(rows, weather):
    """weather.rainfall at the last sample before each lap start (0 when none)."""
    r = rows.assign(_i=np.arange(len(rows)))[["_i", "session_key", "t_start"]]
    if weather is None or len(weather) == 0:
        return np.zeros(len(rows), dtype=int)
    w = weather[["session_key", "date", "rainfall"]].copy()
    w["session_key"] = w["session_key"].astype("Int64")
    w["t"] = pd.to_datetime(w["date"], utc=True, format="ISO8601").dt.as_unit(r["t_start"].dt.unit)
    w["rainfall"] = pd.to_numeric(w["rainfall"], errors="coerce").fillna(0).astype(int)
    m = pd.merge_asof(r.sort_values("t_start"), w[["session_key", "t", "rainfall"]].sort_values("t"),
                      left_on="t_start", right_on="t", by="session_key", direction="backward",
                      allow_exact_matches=False).sort_values("_i")
    return m["rainfall"].fillna(0).astype(int).to_numpy()


def status_at_start(rows, periods):
    """SC and VSC flags for a period containing the lap start (sensitivity to the concurrent flags)."""
    out = {}
    for kind in ("SC", "VSC"):
        p = periods[periods["kind"] == kind][["session_key", "t0", "t1"]].copy()
        p["session_key"] = p["session_key"].astype("Int64")
        j = rows[["session_key", "t_start"]].reset_index().merge(p, on="session_key")
        hit = (j["t_start"] >= j["t0"]) & (j["t_start"] < j["t1"])
        out[kind.lower()] = rows.index.isin(j.loc[hit.fillna(False).astype(bool), "index"])
    return out


def assemble(windows, status, stop_tab, stints, weather, sessions, loss):
    """Risk set with every baseline feature; rows without a stint are dropped and counted."""
    rows = tyre_state(risk_set(windows, status, stop_tab), stints)
    n_no_stint = int((~rows["has_stint"]).sum())
    rows = rows[rows["has_stint"]].reset_index(drop=True)
    rows = rows.merge(gap_behind(windows), on=KEYS + ["lap_number"], how="left")
    rows["gap_behind"] = rows["gap_behind"].fillna(GAP_CAP_S)
    ss = sessions[["session_key", "season", "round"]].copy()
    ss["session_key"] = ss["session_key"].astype("Int64")
    lo = loss.copy()
    lo["session_key"] = lo["session_key"].astype("Int64")
    rows = rows.merge(ss, on="session_key", how="left").merge(lo, on="session_key", how="left")
    rows["progress"] = rows["lap_number"] / rows["last_lap"]
    rows["gap_minus_loss"] = (rows["gap_behind"] - rows["pit_loss"]).clip(-GAP_CLIP_S, GAP_CLIP_S)
    rows["free_stop"] = rows["gap_behind"] > rows["pit_loss"]
    rows["rain"] = rain_at_start(rows, weather)
    wet = rows["compound"].isin(WET)
    rows["mismatch"] = ((rows["rain"] == 1) & rows["compound"].isin(DRY)) | ((rows["rain"] == 0) & wet)
    return rows, {"rows_without_stint": n_no_stint}


def out_laps(stop_tab):
    """Out-laps (in-lap + 1) of every stop, per session and driver."""
    s = _keys(stop_tab)
    s = s[s["is_stop"]]
    return s.assign(lap=s["pit_lap"].astype(int) + 1)[KEYS + ["lap"]].drop_duplicates()


def radio_features(rows, msgs, windows, outs, covered, keep_echo=False, text_laps=TEXT_LAPS, k=SHRINK_LAPS):
    """Traffic, lexicon and phrase features per row from messages stamped on earlier laps of the same driver."""
    m = _keys(msgs.dropna(subset=["lap", "session_key"]))
    m["lap"] = m["lap"].astype(int)
    w = _keys(windows).dropna(subset=["t_start"])
    w = w[w["lap_number"] >= 2]
    if not keep_echo:
        o = outs.assign(_o=True)
        m = m.merge(o, on=KEYS + ["lap"], how="left")
        m = m[~m["_o"].fillna(False).astype(bool)].drop(columns="_o")
        w = w.merge(o.rename(columns={"lap": "lap_number"}), on=KEYS + ["lap_number"], how="left")
        w = w[~w["_o"].fillna(False).astype(bool)].drop(columns="_o")
    m = m[m["lap"] >= 2]
    per = m.groupby(KEYS + ["lap"]).agg(n=("lap", "size"), pa=("pit_any", "max"), so=("stay_out", "max"),
                                         ph=("phrase", "max")).reset_index()
    out = rows[KEYS + ["lap_number", "t_start"]].copy()
    for j in range(1, max(2, text_laps) + 1):
        s = per.assign(lap_number=per["lap"] + j).drop(columns="lap").rename(
            columns={"n": f"n{j}", "pa": f"pa{j}", "so": f"so{j}", "ph": f"ph{j}"})
        out = out.merge(s, on=KEYS + ["lap_number"], how="left")
    f = lambda c: out[c].fillna(0).astype(float)
    res = pd.DataFrame(index=rows.index)
    res["m1"] = (f("n1") >= 1).astype(float).to_numpy()
    res["m2"] = (f("n2") >= 1).astype(float).to_numpy()
    res["pit_any"] = np.max([f(f"pa{j}") for j in range(1, text_laps + 1)], axis=0)
    res["stay_out"] = np.max([f(f"so{j}") for j in range(1, text_laps + 1)], axis=0)
    res["phrase"] = np.max([f(f"ph{j}") for j in range(1, text_laps + 1)], axis=0)

    cm = per.sort_values(KEYS + ["lap"]).copy()
    cm["cum"] = cm.groupby(KEYS)["n"].cumsum()
    q = rows[KEYS + ["lap_number"]].assign(_i=np.arange(len(rows)), upto=rows["lap_number"] - BASE_GAP)
    a = pd.merge_asof(q.sort_values("upto"), cm[KEYS + ["lap", "cum"]].sort_values("lap"), left_on="upto",
                      right_on="lap", by=KEYS, direction="backward").sort_values("_i")
    big_m = a["cum"].fillna(0).to_numpy(float)
    wl = w[KEYS + ["lap_number"]].sort_values(KEYS + ["lap_number"]).copy()
    wl["cnt"] = wl.groupby(KEYS).cumcount() + 1
    b = pd.merge_asof(q.sort_values("upto"), wl.rename(columns={"lap_number": "lap"}).sort_values("lap"),
                      left_on="upto", right_on="lap", by=KEYS, direction="backward").sort_values("_i")
    big_n = b["cnt"].fillna(0).to_numpy(float)

    fleet = np.zeros(len(rows))
    t_msg = m.merge(w[KEYS + ["lap_number", "t_start"]].rename(columns={"lap_number": "lap"}), on=KEYS + ["lap"],
                    how="inner")
    tm = t_msg["t_msg_utc"] if "t_msg_utc" in t_msg.columns else t_msg["t_start"]
    t_msg = t_msg.assign(tm=tm)
    w_end = w.dropna(subset=["t_end"])
    for key, idx in rows.groupby("session_key").indices.items():
        ts = _us(rows["t_start"])[idx]
        mt = np.sort(_us(t_msg.loc[t_msg["session_key"] == key, "tm"]))
        le = np.sort(_us(w_end.loc[w_end["session_key"] == key, "t_end"]))
        nm = np.searchsorted(mt, ts, side="left")
        nl = np.searchsorted(le, ts, side="right")
        fleet[idx] = np.where(nl > 0, nm / np.maximum(nl, 1), 0.0)
    rate = (big_m + k * fleet) / (big_n + k)
    res["log_rate"] = np.log(rate + RATE_FLOOR)
    cov = rows["session_key"].isin(list(covered)).to_numpy()
    res["no_cov"] = (~cov).astype(float)
    for c in ["m1", "m2", "pit_any", "stay_out", "phrase"]:
        res[c] = np.where(cov, res[c], 0.0)
    res["log_rate"] = np.where(cov, res["log_rate"], np.log(RATE_FLOOR))
    res["fleet_rate"] = np.where(cov, fleet, 0.0)
    return res


def message_flags(msgs, phrase_set):
    """Per message: lexicon PIT_ANY and STAY_OUT, and whether any n-gram of the text is in phrase_set."""
    pit_any = msgs["PIT_NOW"].fillna(False).astype(bool) | msgs["PIT_FUTURE"].fillna(False).astype(bool)
    norm = lexicon.normalised(msgs["text"].fillna(""))
    nmax = max([len(p.split()) for p in phrase_set], default=1)
    grams = [phrases.ngrams(t.split(), nmax) for t in norm]
    ps = set(phrase_set)
    return msgs.assign(pit_any=pit_any.astype(float), stay_out=msgs["STAY_OUT"].fillna(False).astype(float),
                       phrase=[float(bool(g & ps)) for g in grams])


def placebo_shift(msgs, windows, rng, lo=5):
    """Messages moved to circularly shifted laps within each driver-race; time set to the new lap's start."""
    m = _keys(msgs.dropna(subset=["lap", "session_key"]))
    m["lap"] = m["lap"].astype(int)
    w = _keys(windows).dropna(subset=["t_start"])
    nl = w.groupby(KEYS)["lap_number"].max().rename("N").reset_index()
    nl["u"] = [int(rng.integers(lo, n - lo + 1)) if n >= 2 * lo else int(rng.integers(1, max(n, 2)))
               for n in nl["N"]]
    m = m.merge(nl, on=KEYS)
    m["lap"] = (m["lap"] - 1 + m["u"]) % m["N"] + 1
    m = m.merge(w[KEYS + ["lap_number", "t_start"]].rename(columns={"lap_number": "lap"}), on=KEYS + ["lap"],
                how="left")
    m["t_msg_utc"] = m["t_start"]
    return m.drop(columns=["N", "u", "t_start"])


def spline_knots(x, q=SPLINE_Q):
    """Knots at fixed quantiles of the training values."""
    return np.quantile(np.asarray(x, float), q)


def ncs_basis(x, knots):
    """Restricted (natural) cubic spline basis without intercept: x and K-2 nonlinear terms (Harrell, 2015, s. 2.4.5)."""
    x = np.asarray(x, float)
    t = np.asarray(knots, float)
    k = len(t)
    norm = (t[-1] - t[0]) ** 2
    p = lambda u: np.maximum(u, 0.0) ** 3
    cols = [x]
    for j in range(k - 2):
        cols.append((p(x - t[j]) - p(x - t[-2]) * (t[-1] - t[j]) / (t[-1] - t[-2])
                     + p(x - t[-1]) * (t[-2] - t[j]) / (t[-1] - t[-2])) / norm)
    return np.column_stack(cols)


def base_columns(d, knots):
    """Baseline design columns (no intercept) as a DataFrame."""
    X = {}
    for c in COMPOUNDS:
        X[f"cmp_{c}"] = (d["compound"] == c).astype(float).to_numpy()
    age = d["tyre_age"].to_numpy(float)
    for j, col in enumerate(ncs_basis(age, knots["age"]).T):
        X[f"age_s{j}"] = col
    for c in COMPOUNDS:
        X[f"age_x_{c}"] = age * X[f"cmp_{c}"]
    prog = d["progress"].to_numpy(float)
    for j, col in enumerate(ncs_basis(prog, knots["progress"]).T):
        X[f"prog_s{j}"] = col
    un = d["rule_unmet"].astype(float).to_numpy()
    X["rule_unmet"] = un
    X["unmet_x_prog"] = un * prog
    X["gap_minus_loss"] = d["gap_minus_loss"].to_numpy(float)
    X["free_stop"] = d["free_stop"].astype(float).to_numpy()
    sc, vsc = d["sc"].astype(float).to_numpy(), d["vsc"].astype(float).to_numpy()
    X["sc"], X["vsc"], X["sc_x_age"], X["vsc_x_age"] = sc, vsc, sc * age, vsc * age
    X["rain"] = d["rain"].astype(float).to_numpy()
    X["mismatch"] = d["mismatch"].astype(float).to_numpy()
    X["s2026"] = (d["season"] == 2026).astype(float).to_numpy()
    return pd.DataFrame(X, index=d.index)


def model_columns(d, knots, extra):
    """Intercept, baseline columns and the named radio columns."""
    X = base_columns(d, knots)
    for c in extra:
        X[c] = d[c].to_numpy(float)
    X.insert(0, "const", 1.0)
    return X


MODELS = {"B": [], "R": TRAFFIC + TEXT, "R_T": TRAFFIC, "R_X": TEXT}


def fit(X, y):
    """Logistic GLM by IRLS; columns constant in the training rows are dropped and get coefficient 0."""
    keep = [c for c in X.columns if c == "const" or X[c].std() > 0]
    res = sm.GLM(np.asarray(y, float), X[keep].to_numpy(float), family=sm.families.Binomial()).fit(
        method="IRLS", maxiter=100)
    beta = pd.Series(0.0, index=X.columns)
    beta[keep] = res.params
    se = pd.Series(np.nan, index=X.columns)
    se[keep] = res.bse
    plain = [c for c in keep if "_s" not in c or c.endswith("_s0")]
    big = [c for c in plain if abs(beta[c]) >= MAX_ABS_BETA]
    info = {"converged": bool(res.converged), "iterations": int(res.fit_history["iteration"]),
            "max_abs_beta": float(np.max(np.abs(beta[plain]))),
            "max_abs_beta_spline": float(np.max(np.abs(beta[keep]))),
            "separation_suspect": big,
            "condition_number": float(np.linalg.cond(X[keep].to_numpy(float))),
            "dropped": [c for c in X.columns if c not in keep], "n": int(len(y)), "events": int(np.sum(y))}
    info["ok"] = info["converged"]
    return beta, se, info


def predict(beta, X):
    """Stop probability for each row."""
    z = X[beta.index].to_numpy(float) @ beta.to_numpy(float)
    return 1.0 / (1.0 + np.exp(-z))


def brier_skill(p_new, p_ref, y):
    """1 - sum of squared errors of p_new over those of p_ref."""
    y = np.asarray(y, float)
    return 1.0 - np.sum((p_new - y) ** 2) / np.sum((p_ref - y) ** 2)


def log_loss(p, y, eps=1e-12):
    """Mean negative log-likelihood per row."""
    p = np.clip(p, eps, 1 - eps)
    y = np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def auc(p, y):
    """Area under the ROC curve from ranks (Mann-Whitney)."""
    y = np.asarray(y, bool)
    r = pd.Series(p).rank().to_numpy()
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else np.nan


def calibration(p, y, eps=1e-12):
    """Intercept and slope of the logistic recalibration of y on logit(p)."""
    p = np.clip(p, eps, 1 - eps)
    z = np.log(p / (1 - p))
    if np.ptp(z) == 0:
        return np.nan, np.nan
    res = sm.GLM(np.asarray(y, float), sm.add_constant(z, has_constant="add"), family=sm.families.Binomial()).fit()
    return float(res.params[0]), float(res.params[1])


def reliability(p, y, bins=10):
    """Mean prediction, observed rate and count per decile of p."""
    d = pd.DataFrame({"p": p, "y": np.asarray(y, float)})
    d["bin"] = pd.qcut(d["p"].rank(method="first"), bins, labels=False)
    g = d.groupby("bin").agg(p_mean=("p", "mean"), y_rate=("y", "mean"), n=("y", "size"))
    return g.reset_index()


def alarm_threshold(p_train, y_train, rate):
    """Threshold giving the stated false-alarm rate on the training non-stop rows."""
    return float(np.quantile(np.asarray(p_train)[np.asarray(y_train) == 0], 1 - rate))


def hit_rates(d, p, tau):
    """Share of stops with p >= tau on the in-lap, and on the in-lap or the lap before."""
    x = d[KEYS + ["lap_number", "y"]].assign(alarm=np.asarray(p) >= tau)
    prev = x[KEYS + ["lap_number", "alarm"]].assign(lap_number=x["lap_number"] + 1).rename(
        columns={"alarm": "alarm_prev"})
    x = x.merge(prev, on=KEYS + ["lap_number"], how="left")
    s = x[x["y"] == 1]
    early = s["alarm"] | s["alarm_prev"].fillna(False).astype(bool)
    return float(s["alarm"].mean()), float(early.mean())


def race_bootstrap(race, y, p_new, p_ref, reps, rng, q=(0.025, 0.975)):
    """BSS and log-loss difference (ref - new, per row) with race-resampling percentile intervals."""
    y = np.asarray(y, float)
    codes, uniq = pd.factorize(pd.Series(race))
    k = len(uniq)
    se_n = np.bincount(codes, (p_new - y) ** 2, k)
    se_r = np.bincount(codes, (p_ref - y) ** 2, k)
    ll = lambda p: -(y * np.log(np.clip(p, 1e-12, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-12, 1)))
    ld = np.bincount(codes, ll(p_ref) - ll(p_new), k)
    nr = np.bincount(codes, minlength=k).astype(float)
    w = np.zeros((reps, k))
    draws = rng.integers(0, k, (reps, k))
    for i in range(reps):
        w[i] = np.bincount(draws[i], minlength=k)
    bss = 1.0 - (w @ se_n) / (w @ se_r)
    lld = (w @ ld) / (w @ nr)
    point = {"bss": 1.0 - se_n.sum() / se_r.sum(), "logloss_diff": ld.sum() / nr.sum()}
    return point, {"bss": np.quantile(bss, q).tolist(), "logloss_diff": np.quantile(lld, q).tolist()}, bss


def pooled_phrases(disc, grams, min_msgs, q):
    """Grams significant in the pooled stratified exact test after the Tarone screen and BH."""
    m = disc.assign(team_all="ALL")
    totals = phrases.stratum_totals(m, "team_all")
    ex = phrases.explode_grams(m, grams, "team_all")
    cand = phrases.candidates(ex, min_msgs)
    tab = phrases.test_table(ex, cand, totals)
    if tab.empty:
        return []
    rej, _, _ = phrases.tarone_bh(tab["p"].to_numpy(), tab["p_min"].to_numpy(), q)
    return sorted(tab.loc[rej, "gram"].tolist())
