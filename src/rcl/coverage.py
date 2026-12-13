import hashlib
import json
from pathlib import Path

import pandas as pd

from rcl import ingest


def cached_get(cache_dir, endpoint, **params):
    """OpenF1 endpoint through a local JSON cache keyed on endpoint and parameters."""
    tag = "&".join(f"{k}={params[k]}" for k in sorted(params))
    path = Path(cache_dir) / f"{endpoint}_{hashlib.sha1(tag.encode()).hexdigest()[:16]}.json"
    if path.exists():
        return pd.DataFrame(json.loads(path.read_text()))
    df = ingest.openf1_get(endpoint, **params)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(df.to_json(orient="records"))
    return df


def race_sessions(years, cache_dir, max_round=None):
    """Held race sessions per year in start order with derived round, cut at max_round[year]."""
    max_round = max_round or {}
    frames = []
    for y in years:
        s = cached_get(cache_dir, "sessions", year=y, session_name="Race")
        if s.empty:
            continue
        if "is_cancelled" in s.columns:
            s = s[~s["is_cancelled"].fillna(False).astype(bool)]
        s = s.reset_index(drop=True)
        s["date_start"] = ingest.to_utc(s["date_start"])
        s["date_end"] = ingest.to_utc(s["date_end"])
        s = s.sort_values("date_start").reset_index(drop=True)
        s = s.assign(season=y, round=s.index + 1)
        if y in max_round:
            s = s[s["round"] <= max_round[y]]
        frames.append(s[["session_key", "season", "round", "date_start", "date_end"]])
    out = pd.concat(frames, ignore_index=True)
    return out.assign(session_key=out["session_key"].astype("Int64"))


def openf1_race_clips(sessions, cache_dir):
    """OpenF1 radio clips and driver keys for each listed session."""
    clips, keys = [], []
    for key in sessions["session_key"].astype(int):
        c = ingest.openf1_clips(cached_get(cache_dir, "team_radio", session_key=key))
        if len(c):
            clips.append(c.assign(session_key=key))
        d = cached_get(cache_dir, "drivers", session_key=key)
        if len(d):
            keys.append(ingest.driver_key(d).assign(session_key=key))
    if clips:
        clip_df = pd.concat(clips, ignore_index=True)
    else:
        clip_df = pd.DataFrame(columns=ingest.CLIP_COLUMNS + ["session_key"])
    key_df = pd.concat(keys, ignore_index=True).drop_duplicates(["session_key", "driver_number"])
    clip_df["session_key"] = clip_df["session_key"].astype("Int64")
    key_df["session_key"] = key_df["session_key"].astype("Int64")
    return clip_df, key_df


def hf_all_clips(meta):
    """All Hugging Face clips in the common schema with race id, session date and season."""
    m = meta.reset_index(drop=True)
    return pd.DataFrame({
        "source": "hf",
        "source_id": m["id"].astype(str),
        "driver_number": m["racing_number"].astype(str).str.strip(),
        "t_msg_utc": ingest.to_utc(m["message_timestamp"]),
        "audio_ref": m["id"].astype(str),
        "race_id": m["race_id"].astype(str),
        "session_date": m["session_date"].astype(str),
        "season": m["race_id"].astype(str).str[:4].astype(int),
    })


def match_hf_races(hf, sessions):
    """OpenF1 session_key for each Hugging Face race_id when exactly one session is within one day."""
    races = hf[["race_id", "session_date", "season"]].drop_duplicates("race_id").reset_index(drop=True)
    races["ref"] = pd.to_datetime(races["session_date"]).dt.tz_localize("UTC")
    cross = races.merge(sessions[["session_key", "date_start"]], how="cross")
    cross = cross[(cross["date_start"] - cross["ref"]).abs() <= ingest.SESSION_MATCH_TOL]
    n = cross.groupby("race_id").size()
    races["n_candidates"] = races["race_id"].map(n).fillna(0).astype(int)
    one = cross[cross["race_id"].map(n) == 1].set_index("race_id")["session_key"]
    races["session_key"] = races["race_id"].map(one).astype("Int64")
    return races[["race_id", "season", "session_key", "n_candidates"]]


def session_driver(clips):
    """Driver number made unique per session, for matching within a session only."""
    return clips["session_key"].astype(str) + "|" + clips["driver_number"].astype(str)


def overlap_pairs(hf, of):
    """Nearest same-driver, same-session OpenF1 clip for each session-matched Hugging Face clip."""
    a = hf[hf["session_key"].notna()]
    a = a.assign(driver_number=session_driver(a))
    b = of.assign(driver_number=session_driver(of))
    return ingest.nearest_partner(a, b)


def per_session_counts(sessions, clips):
    """Clip counts per OpenF1 race session, zero where a session has no clips."""
    timed = clips[clips["session_key"].notna()]
    g = timed.groupby("session_key")
    counts = pd.DataFrame({
        "n_hf": g["source"].apply(lambda s: int((s == "hf").sum())),
        "n_openf1": g["source"].apply(lambda s: int((s == "openf1").sum())),
        "n_openf1_window": timed[(timed["source"] == "openf1") & timed["in_window"]]
        .groupby("session_key").size(),
        "n_teams_kept": timed[timed["dup_of"].isna() & timed["in_window"] & timed["team"].notna()]
        .groupby("session_key")["team"].nunique(),
    })
    out = sessions.merge(counts, left_on="session_key", right_index=True, how="left")
    cols = ["n_hf", "n_openf1", "n_openf1_window", "n_teams_kept"]
    out[cols] = out[cols].fillna(0).astype(int)
    return out
