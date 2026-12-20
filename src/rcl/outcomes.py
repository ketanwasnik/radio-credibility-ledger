import numpy as np
import pandas as pd

from rcl import ingest

PATTERNS = {
    "VSC_START": r"\b(?:vsc|virtual safety car) deployed\b",
    "VSC_END": r"\b(?:vsc|virtual safety car) ending\b",
    "SC_START": r"(?<!virtual )\bsafety car deployed\b",
    "SC_END": r"\bsafety car in this lap\b",
    "RED": r"\bred flag\b",
    "RESTART": r"\b(?:standing|rolling) start\b",
    "PIT_CLOSED": r"\bpit (?:lane )?entry closed\b",
    "PIT_OPEN": r"\bpit (?:lane )?entry open(?:ed)?\b",
    "CHEQUERED": r"\bchequered flag\b",
}
REPLACED_BY = {"VSC": ("SC_START", "RED"), "SC": ("RED",), "RED": (), "PIT_CLOSED": ()}
BENIGN = r"\bcar \d+|\bsector \d+|^track clear$|pit exit open|through the pit lane|chequered flag"
PENALTY = r"\b(5|10) second time penalty for car (\d+)\b"
KINDS = {"SC": ("SC_START", "SC_END"), "VSC": ("VSC_START", "VSC_END"),
         "RED": ("RED", "RESTART"), "PIT_CLOSED": ("PIT_CLOSED", "PIT_OPEN")}
EXCLUSION_ORDER = ("no_lap", "lap_1", "final_laps", "red_flag", "sc_vsc", "pit_closed", "rain_change", "retired")


def _tag(rc):
    text = rc["message"].fillna("").astype(str).str.lower()
    out = pd.Series(pd.NA, index=rc.index, dtype="object")
    for name, pat in PATTERNS.items():
        hit = text.str.contains(pat, regex=True) & out.isna()
        out[hit] = name
    return out


def status_periods(rc, session_end):
    """Status periods (SC, VSC, RED, PIT_CLOSED) per session from race-control text; a period ends at its end message, a replacing status, the chequered flag or session end."""
    cols = ["session_key", "kind", "t0", "t1", "closed", "end_by"]
    if rc.empty:
        return pd.DataFrame(columns=cols)
    r = rc.assign(t=ingest.to_utc(rc["date"]), tag=_tag(rc)).dropna(subset=["tag"]).sort_values("t")
    rows = []
    for key, g in r.groupby("session_key"):
        for kind, (a, b) in KINDS.items():
            stops_at = {b: "end_message", "CHEQUERED": "chequered", **{x: "replaced" for x in REPLACED_BY[kind]}}
            ends = g[g["tag"].isin(list(stops_at))]
            last = None
            for t0 in g.loc[g["tag"] == a, "t"]:
                if last is not None and t0 <= last:
                    continue
                nxt = ends[ends["t"] > t0].head(1)
                if len(nxt):
                    t1, by = nxt["t"].iloc[0], stops_at[nxt["tag"].iloc[0]]
                else:
                    t1, by = session_end.get(key, pd.NaT), "session_end"
                rows.append({"session_key": key, "kind": kind, "t0": t0, "t1": t1, "closed": by != "session_end",
                             "end_by": by})
                last = t1
    return pd.DataFrame(rows, columns=cols)


def unmatched(rc):
    """Race-control messages of the SafetyCar and Flag categories that match no status pattern, per-car and per-sector messages left out."""
    text = rc["message"].fillna("").astype(str)
    sel = rc["category"].isin(["SafetyCar", "Flag"]) & _tag(rc).isna() & \
        ~text.str.lower().str.contains(BENIGN, regex=True)
    return text[sel].value_counts()


def pit_messages(rc):
    """All race-control messages that mention the pit, per-car messages left out, with counts."""
    text = rc["message"].fillna("").astype(str)
    sel = text.str.contains(r"\bPIT", case=False, regex=True) & ~text.str.lower().str.contains(r"\bcar \d+", regex=True)
    return text[sel].value_counts()


def lap_status(windows, periods, whole_lap=False):
    """Per session, driver and lap: True for each status whose period overlaps the lap (or contains it, with whole_lap)."""
    w = windows[["session_key", "driver_number", "lap_number", "t_start", "t_end"]].copy()
    for kind in KINDS:
        w[kind.lower()] = False
    for kind in KINDS:
        p = periods[periods["kind"] == kind]
        if p.empty:
            continue
        j = w[["session_key", "driver_number", "lap_number", "t_start", "t_end"]].reset_index().merge(
            p[["session_key", "t0", "t1"]], on="session_key")
        if whole_lap:
            hit = (j["t_start"] >= j["t0"]) & (j["t_end"] <= j["t1"])
        else:
            hit = (j["t_start"] < j["t1"]) & (j["t_end"] > j["t0"])
        idx = j.loc[hit.fillna(False).astype(bool), "index"].unique()
        w.loc[idx, kind.lower()] = True
    return w


def stops(pits, stints, periods, offsets=(0, 1, 2)):
    """Pit records with new_stint (a stint starts at in-lap + an allowed offset, one pit record per stint start), red-flag overlap and is_stop."""
    s = stints.dropna(subset=["lap_start"]).copy()
    s["driver_number"] = s["driver_number"].astype(int).astype(str)
    s["session_key"] = s["session_key"].astype("Int64")
    s = s[s["stint_number"].astype(int) > 1][["session_key", "driver_number", "lap_start"]].drop_duplicates()
    s["lap_start"] = s["lap_start"].astype(int)
    p = pits.copy().reset_index(drop=True)
    p["session_key"] = p["session_key"].astype("Int64")
    j = p.reset_index().merge(s, on=["session_key", "driver_number"])
    j["offset"] = j["lap_start"] - j["pit_lap"]
    j = j[j["offset"].isin(offsets)]
    j = j.assign(cost=(j["offset"] - 1).abs()).sort_values(["cost", "t_pit"])
    j = j.drop_duplicates(["session_key", "driver_number", "lap_start"]).drop_duplicates("index")
    p["stint_offset"] = j.set_index("index")["offset"].reindex(p.index)
    p["new_stint"] = p["stint_offset"].notna()
    red = periods[periods["kind"] == "RED"][["session_key", "t0", "t1"]]
    jr = p.reset_index().merge(red, on="session_key")
    inside = (jr["t_entry"].fillna(jr["t_pit"]) < jr["t1"]) & (jr["t_pit"] > jr["t0"])
    p["under_red"] = p.index.isin(jr.loc[inside.fillna(False).astype(bool), "index"])
    p["is_stop"] = p["new_stint"] & ~p["under_red"]
    return p


def stint_offsets(pits, stints):
    """Offset (laps) from each pit record's in-lap to the same driver's stint start closest to in-lap + 1 (offsets below -1 ignored)."""
    s = stints.dropna(subset=["lap_start"]).copy()
    s["driver_number"] = s["driver_number"].astype(int).astype(str)
    s["session_key"] = s["session_key"].astype("Int64")
    s = s[s["stint_number"].astype(int) > 1]
    pits = pits.reset_index(drop=True)
    j = pits.reset_index().assign(session_key=pits["session_key"].astype("Int64").to_numpy()).merge(
        s[["session_key", "driver_number", "lap_start"]], on=["session_key", "driver_number"], how="left")
    j["offset"] = j["lap_start"] - j["pit_lap"]
    j = j[j["offset"] >= -1].assign(cost=lambda x: (x["offset"] - 1).abs()).sort_values(["cost", "offset"])
    j = j.drop_duplicates("index").set_index("index")["offset"]
    return j.reindex(range(len(pits))).value_counts(dropna=False).sort_index()


def penalty_flags(stop_tab, rc):
    """Flag each driver's first stop after a race-control message announcing a 5 or 10 second time penalty for that car."""
    out = stop_tab.assign(penalty_stop=False)
    if rc.empty:
        return out, 0
    m = rc["message"].fillna("").astype(str).str.lower().str.extract(PENALTY)
    pen = rc.assign(driver_number=m[1], t=ingest.to_utc(rc["date"])).dropna(subset=["driver_number"])
    pen["session_key"] = pen["session_key"].astype("Int64")
    st = out[out["is_stop"]].sort_values("t_pit")
    for _, r in pen.iterrows():
        cand = st[(st["session_key"] == r["session_key"]) & (st["driver_number"] == r["driver_number"]) & (st["t_pit"] > r["t"])]
        if len(cand):
            out.loc[cand.index[0], "penalty_stop"] = True
    return out, int(len(pen))


def rain_changes(weather):
    """Per session, rainfall samples with a running count of state changes."""
    w = weather.dropna(subset=["rainfall"]).copy()
    w["t"] = ingest.to_utc(w["date"])
    w["session_key"] = w["session_key"].astype("Int64")
    w = w.sort_values(["session_key", "t"])
    r = w["rainfall"].astype(float)
    w["n_change"] = (r != r.groupby(w["session_key"]).shift()).astype(int).groupby(w["session_key"]).cumsum()
    return w[["session_key", "t", "n_change"]]


def _changed(rain, keys, t0, t1):
    if rain.empty:
        return np.zeros(len(keys), bool)
    rain = rain.assign(session_key=rain["session_key"].astype("int64"), t=rain["t"].dt.as_unit(ingest.TIME_UNIT))
    rain = rain.sort_values("t")
    keys = np.asarray(keys).astype("int64")
    t0 = pd.Series(t0).dt.as_unit(ingest.TIME_UNIT).to_numpy()
    t1 = pd.Series(t1).dt.as_unit(ingest.TIME_UNIT).to_numpy()
    a = pd.DataFrame({"session_key": keys, "t": t0, "i": np.arange(len(keys))}).sort_values("t")
    b = pd.DataFrame({"session_key": keys, "t": t1, "i": np.arange(len(keys))}).sort_values("t")
    a["t"] = a["t"].dt.tz_localize("UTC") if a["t"].dt.tz is None else a["t"]
    b["t"] = b["t"].dt.tz_localize("UTC") if b["t"].dt.tz is None else b["t"]
    ra = pd.merge_asof(a, rain, on="t", by="session_key").sort_values("i")["n_change"].to_numpy()
    rb = pd.merge_asof(b, rain, on="t", by="session_key").sort_values("i")["n_change"].to_numpy()
    return np.nan_to_num(ra, nan=-1) != np.nan_to_num(rb, nan=-1)


def label(claims, window, status, stop_tab, last_lap, rain, mode="pit", keep_sc=False, drop_penalty=False,
          tail_laps=3):
    """Label each claim corroborated, contradicted or excluded (first reason) for a lap window (lo, hi) relative to its lap."""
    c = claims.copy()
    c["session_key"] = c["session_key"].astype("Int64")
    c["driver_number"] = c["driver_number"].astype(int).astype(str)
    lo, hi = window
    c["reason"] = pd.Series(pd.NA, index=c.index, dtype="object")

    def mark(sel, why):
        c.loc[np.asarray(sel, bool) & c["reason"].isna().to_numpy(), "reason"] = why

    mark(c["lap"].isna(), "no_lap")
    L = c["lap"].fillna(-10).astype(int)
    mark(L == 1, "lap_1")
    last = c["session_key"].map(last_lap).fillna(10 ** 6).astype(int)
    first = np.minimum(L + lo, L)
    mark((L + hi) > last - tail_laps, "final_laps")

    rows = c.reset_index()[["index", "session_key", "driver_number"]].assign(L=L.to_numpy(), f=first.to_numpy())
    span = rows.loc[rows.index.repeat(hi - min(lo, 0) + 1)].copy()
    span["lap_number"] = span["f"] + span.groupby("index").cumcount()
    st = span.merge(status, on=["session_key", "driver_number", "lap_number"], how="left")
    agg = st.groupby("index").agg(red=("red", "max"), sc=("sc", "max"), vsc=("vsc", "max"),
                                  pit_closed=("pit_closed", "max"))
    agg = agg.reindex(c.index)
    mark(agg["red"].fillna(False).astype(bool), "red_flag")
    if not keep_sc:
        mark((agg["sc"].fillna(False) | agg["vsc"].fillna(False)).astype(bool), "sc_vsc")
    mark(agg["pit_closed"].fillna(False).astype(bool), "pit_closed")

    key = status.set_index(["session_key", "driver_number", "lap_number"])
    t0 = key["t_start"].reindex(list(zip(c["session_key"], c["driver_number"], L))).to_numpy()
    t1 = key["t_end"].reindex(list(zip(c["session_key"], c["driver_number"], L + hi))).to_numpy()
    has_end = pd.notna(t1)
    ok = pd.notna(t0) & has_end
    ch = np.zeros(len(c), bool)
    if ok.any():
        ch[ok] = _changed(rain, c["session_key"].to_numpy()[ok], pd.to_datetime(t0[ok], utc=True),
                          pd.to_datetime(t1[ok], utc=True))
    mark(ch, "rain_change")
    mark(~has_end, "retired")

    sp = stop_tab[stop_tab["is_stop"]]
    if drop_penalty:
        sp = sp[~sp["penalty_stop"]]
    j = c.reset_index()[["index", "session_key", "driver_number"]].assign(L=L.to_numpy()).merge(
        sp[["session_key", "driver_number", "pit_lap"]], on=["session_key", "driver_number"], how="left")
    d = j["pit_lap"] - j["L"]
    j["in_win"] = ((d >= lo) & (d <= hi)).fillna(False).astype(bool)
    j["absd"] = d.abs()
    hit = j.groupby("index")["in_win"].any().reindex(c.index).fillna(False).astype(bool)
    near = j.sort_values("absd").drop_duplicates("index").set_index("index")
    c["nearest_offset"] = (near["pit_lap"] - near["L"]).reindex(c.index)
    corr = hit if mode == "pit" else ~hit
    c["label"] = np.where(c["reason"].notna(), "excluded", np.where(corr, "corroborated", "contradicted"))
    return c
