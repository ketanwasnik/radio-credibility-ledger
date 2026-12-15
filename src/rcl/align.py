import numpy as np
import pandas as pd

from rcl import coverage, ingest, wer

YEARS = (2023, 2024, 2025, 2026)
MAX_ROUND = {2026: 12}
CALL_PATTERN = r"\bbox box\b|\bbox (?:this lap|now)\b"  # ASSUMED: immediate-stop wording
BOX_PATTERN = wer.KEYWORDS["box"]
PERIODS = {2023: "2023-2024", 2024: "2023-2024", 2025: "2025-2026", 2026: "2025-2026"}


def open_sessions(cache_dir):
    """Race sessions whose lap and pit data may be requested: history plus open rounds only."""
    return coverage.race_sessions(YEARS, cache_dir, max_round=MAX_ROUND)


def _key(df):
    return df["session_key"].astype("Int64").astype(str) + "|" + df["driver_number"].astype(str)


def text_flags(df):
    """Immediate-call and any-box flags on normalised transcript text."""
    norm = df["text"].fillna("").map(lambda t: " ".join(wer.normalise(t)))
    return df.assign(is_call=norm.str.contains(CALL_PATTERN, regex=True),
                     is_box=norm.str.contains(BOX_PATTERN, regex=True))


def lap_windows(laps):
    """Start and end (UTC) of each lap per session and driver; the last lap ends after its own duration."""
    cols = ["session_key", "driver_number", "lap_number", "t_start", "t_end", "is_pit_out_lap"]
    if laps.empty:
        return pd.DataFrame(columns=cols)
    lp = laps.dropna(subset=["date_start", "lap_number"]).copy()
    lp["session_key"] = lp["session_key"].astype("Int64")
    lp["driver_number"] = lp["driver_number"].astype(int).astype(str)
    lp["lap_number"] = lp["lap_number"].astype("Int64")
    lp["t_start"] = ingest.to_utc(lp["date_start"])
    lp = lp.drop_duplicates(["session_key", "driver_number", "lap_number"])
    lp = lp.sort_values(["session_key", "driver_number", "lap_number"]).reset_index(drop=True)
    nxt = lp.groupby(["session_key", "driver_number"])["t_start"].shift(-1)
    gap_ok = lp.groupby(["session_key", "driver_number"])["lap_number"].shift(-1) == lp["lap_number"] + 1
    own = lp["t_start"] + pd.to_timedelta(pd.to_numeric(lp["lap_duration"], errors="coerce"), unit="s")
    lp["t_end"] = nxt.where(gap_ok.fillna(False).astype(bool), own)
    lp["is_pit_out_lap"] = lp["is_pit_out_lap"].fillna(False).astype(bool)
    return lp[cols]


def assign_laps(msgs, windows):
    """Lap containing each message (start <= t < end) for the same session and driver; NA outside every lap."""
    left = msgs.assign(_k=_key(msgs), t_msg_utc=msgs["t_msg_utc"].dt.as_unit(ingest.TIME_UNIT))
    left = left.sort_values("t_msg_utc")
    right = windows.assign(_k=_key(windows), t_start=windows["t_start"].dt.as_unit(ingest.TIME_UNIT))
    right = right[["_k", "t_start", "t_end", "lap_number"]].sort_values("t_start")
    m = pd.merge_asof(left, right, left_on="t_msg_utc", right_on="t_start", by="_k",
                      direction="backward")
    inside = (m["t_msg_utc"] < m["t_end"]).fillna(False).astype(bool)
    m["lap"] = m["lap_number"].where(inside).astype("Int64")
    return m.drop(columns=["_k", "t_start", "t_end", "lap_number"]).reset_index(drop=True)


def pit_table(pit):
    """Pit stops with UTC record time, in-lap, pit-lane time and pit-lane entry time (record time minus lane time)."""
    cols = ["session_key", "driver_number", "pit_lap", "t_pit", "lane_duration", "t_entry"]
    if pit.empty:
        return pd.DataFrame(columns=cols)
    p = pit.dropna(subset=["date", "lap_number"]).copy()
    lane = p["lane_duration"] if "lane_duration" in p.columns else p.get("pit_duration")
    out = pd.DataFrame({
        "session_key": p["session_key"].astype("Int64"),
        "driver_number": p["driver_number"].astype(int).astype(str),
        "pit_lap": p["lap_number"].astype("Int64"),
        "t_pit": ingest.to_utc(p["date"]),
        "lane_duration": pd.to_numeric(lane, errors="coerce"),
    }).reset_index(drop=True)
    return out.assign(t_entry=out["t_pit"] - pd.to_timedelta(out["lane_duration"], unit="s"))


def pit_semantics(pits, windows):
    """Per pit entry: is lap pit_lap + 1 an out-lap, and does the entry time fall in the in-lap or pit lane."""
    keys = ["session_key", "driver_number", "pit_lap"]
    w = windows[["session_key", "driver_number", "lap_number", "t_start", "is_pit_out_lap"]]
    lap_in = w.rename(columns={"lap_number": "pit_lap", "t_start": "t_in_start"})[keys + ["t_in_start"]]
    lap_out = w.assign(pit_lap=w["lap_number"] - 1).rename(
        columns={"t_start": "t_out_start", "is_pit_out_lap": "out_lap_flag"})[
        keys + ["t_out_start", "out_lap_flag"]]
    p = pits.merge(lap_in, on=keys, how="left").merge(lap_out, on=keys, how="left")
    lane = pd.to_timedelta(p["lane_duration"].fillna(0.0), unit="s")
    inside = (p["t_pit"] >= p["t_in_start"]) & (p["t_pit"] <= p["t_out_start"] + lane)
    return p.assign(
        has_out_lap=p["t_out_start"].notna(),
        out_lap_flag=p["out_lap_flag"].fillna(False).astype(bool),
        date_in_lap=inside.fillna(False).astype(bool),
        out_start_minus_pit_s=(p["t_out_start"] - p["t_pit"]).dt.total_seconds(),
    )


def _pairs(msgs, pits):
    m = msgs[msgs["lap"].notna()][["source_id", "session_key", "driver_number", "season", "lap",
                                    "t_msg_utc"]]
    m = m.assign(session_key=m["session_key"].astype("Int64"))
    j = m.merge(pits[["session_key", "driver_number", "pit_lap", "t_pit", "t_entry"]],
                on=["session_key", "driver_number"], how="left")
    j["dlap"] = (j["pit_lap"] - j["lap"]).astype("Float64")
    j["lag_s"] = (j["t_pit"] - j["t_msg_utc"]).dt.total_seconds()
    j["lag_entry_s"] = (j["t_entry"] - j["t_msg_utc"]).dt.total_seconds()
    return j


def nearest_pit(msgs, pits):
    """Per lapped message, the same-driver pit entry nearest in laps, then in time; NaN offsets without one."""
    j = _pairs(msgs, pits)
    j = j.assign(_a=j["dlap"].abs(), _b=j["lag_s"].abs())
    j = j.sort_values(["source_id", "_a", "_b"], na_position="last")
    return j.drop_duplicates("source_id").drop(columns=["_a", "_b"]).reset_index(drop=True)


def forward_lag(msgs, pits, k):
    """Per lapped message, the first same-driver pit entry on the message lap or up to k laps later."""
    j = _pairs(msgs, pits)
    j = j[(j["dlap"] >= 0) & (j["dlap"] <= k)]
    j = j.sort_values(["source_id", "dlap", "t_pit"])
    return j.drop_duplicates("source_id").reset_index(drop=True)


def within_share(nearest, tol):
    """Share of messages with a pit entry within tol laps; a message with no pit entry counts as outside."""
    hit = (nearest["dlap"].abs() <= tol).fillna(False).astype(bool)
    return int(hit.sum()), int(len(hit))


def cluster_bootstrap_median_diff(values, group, cluster, a, b, n_boot, seed, q=(0.05, 0.95)):
    """Median(b) - median(a) with a bootstrap interval resampling clusters within each group (Efron & Tibshirani, 1993, ch. 6)."""
    rng = np.random.default_rng(seed)
    v = pd.Series(np.asarray(values, dtype=float))
    g, c = pd.Series(np.asarray(group)), pd.Series(np.asarray(cluster))
    by = {}
    for name in (a, b):
        sel = g == name
        by[name] = [x.to_numpy() for _, x in v[sel].groupby(c[sel].to_numpy())]
        if not by[name]:
            raise ValueError(f"no values in group {name}")
    point = float(np.median(np.concatenate(by[b])) - np.median(np.concatenate(by[a])))
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        med = []
        for name in (a, b):
            arrs = by[name]
            pick = rng.integers(0, len(arrs), len(arrs))
            med.append(np.median(np.concatenate([arrs[j] for j in pick])))
        diffs[i] = med[1] - med[0]
    lo, hi = np.quantile(diffs, q)
    return point, float(lo), float(hi)
