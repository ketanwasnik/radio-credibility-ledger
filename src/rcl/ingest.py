import time

import pandas as pd
import pyarrow.parquet as pq
import requests
from huggingface_hub import HfApi, HfFileSystem

HF_REPO = "MikCil/f1-team-radio"
HF_META_COLUMNS = ["id", "racing_number", "race_id", "session_date", "message_timestamp"]
OPENF1_BASE = "https://api.openf1.org/v1"
HTTP_TIMEOUT_S = 30  # ASSUMED
MIN_REQUEST_SPACING_S = 0.5  # ASSUMED
MAX_RETRIES = 5  # ASSUMED
BACKOFF_BASE_S = 2.0  # ASSUMED
SESSION_MATCH_TOL = pd.Timedelta(days=1)  # ASSUMED
TIME_UNIT = "us"  # DERIVED: finest resolution in OpenF1 timestamps
CLIP_COLUMNS = ["source", "source_id", "driver_number", "t_msg_utc", "audio_ref"]

_last_request_t = [0.0]


def to_utc(values):
    """Parse ISO 8601 timestamps to UTC at a fixed resolution."""
    return pd.to_datetime(pd.Series(values), utc=True, format="ISO8601").dt.as_unit(TIME_UNIT)


def hf_revision(repo=HF_REPO):
    """Commit sha of the dataset revision being read."""
    return HfApi().dataset_info(repo).sha


def hf_metadata(revision, repo=HF_REPO):
    """Metadata columns of every clip in the dataset, read without the audio column."""
    files = sorted(
        f for f in HfApi().list_repo_files(repo, repo_type="dataset", revision=revision)
        if f.endswith(".parquet")
    )
    if not files:
        raise FileNotFoundError(f"no parquet files in {repo}@{revision}")
    fs = HfFileSystem()
    frames = []
    for f in files:
        with fs.open(f"datasets/{repo}@{revision}/{f}", "rb") as fh:
            frames.append(pq.read_table(fh, columns=HF_META_COLUMNS).to_pandas())
    return pd.concat(frames, ignore_index=True)


def _retry_wait_s(response, attempt):
    header = response.headers.get("Retry-After", "")
    try:
        return max(float(header), 0.0)
    except ValueError:
        return BACKOFF_BASE_S * 2 ** attempt


def _is_no_results(response):
    try:
        detail = str(response.json().get("detail", ""))
    except (ValueError, AttributeError):
        return False
    return "no results" in detail.lower()


def openf1_get(endpoint, **params):
    """One OpenF1 endpoint as a DataFrame, spaced, retried on HTTP 429, empty on a no-results 404."""
    for attempt in range(MAX_RETRIES + 1):
        gap = MIN_REQUEST_SPACING_S - (time.monotonic() - _last_request_t[0])
        if gap > 0:
            time.sleep(gap)
        r = requests.get(f"{OPENF1_BASE}/{endpoint}", params=params, timeout=HTTP_TIMEOUT_S)
        _last_request_t[0] = time.monotonic()
        if r.status_code == 404 and _is_no_results(r):
            return pd.DataFrame()
        if r.status_code != 429:
            r.raise_for_status()
            return pd.DataFrame(r.json())
        if attempt < MAX_RETRIES:
            time.sleep(_retry_wait_s(r, attempt))
    r.raise_for_status()


def openf1_race_sessions(year):
    """Non-cancelled race sessions of one season in start order, with derived round number."""
    s = openf1_get("sessions", year=year, session_name="Race")
    if s.empty:
        raise ValueError(f"no OpenF1 race sessions for {year}")
    if "is_cancelled" in s.columns:
        s = s[~s["is_cancelled"].fillna(False).astype(bool)]
    s = s.reset_index(drop=True)
    s["date_start"] = to_utc(s["date_start"])
    s["date_end"] = to_utc(s["date_end"])
    s = s.sort_values("date_start").reset_index(drop=True)
    return s.assign(round=s.index + 1)


def pick_session(sessions, ref_date):
    """The single session starting within one day of ref_date."""
    ref = pd.Timestamp(ref_date)
    ref = ref.tz_localize("UTC") if ref.tzinfo is None else ref.tz_convert("UTC")
    hit = sessions[(sessions["date_start"] - ref).abs() <= SESSION_MATCH_TOL]
    if len(hit) != 1:
        raise ValueError(f"{len(hit)} race sessions within one day of {ref}")
    return hit.iloc[0]


def hf_race_clips(meta, race_id):
    """Clips of one race from the Hugging Face metadata, in the common clip schema."""
    m = meta[meta["race_id"] == race_id].reset_index(drop=True)
    return pd.DataFrame({
        "source": "hf",
        "source_id": m["id"].astype(str),
        "driver_number": m["racing_number"].astype(str).str.strip(),
        "t_msg_utc": to_utc(m["message_timestamp"]),
        "audio_ref": m["id"].astype(str),
    })


def openf1_clips(radio):
    """OpenF1 team_radio rows in the common clip schema."""
    if radio.empty:
        return pd.DataFrame(columns=CLIP_COLUMNS)
    r = radio.reset_index(drop=True)
    return pd.DataFrame({
        "source": "openf1",
        "source_id": r["recording_url"].astype(str),
        "driver_number": r["driver_number"].astype(int).astype(str),
        "t_msg_utc": to_utc(r["date"]),
        "audio_ref": r["recording_url"].astype(str),
    })


def flag_window(clips, start, end, pre, post):
    """Mark clips inside [start - pre, end + post]."""
    t = clips["t_msg_utc"]
    return clips.assign(in_window=(t >= start - pre) & (t <= end + post))


def driver_key(drivers):
    """Driver number, code and team for one session from the OpenF1 driver list."""
    key = drivers[["driver_number", "name_acronym", "team_name"]].rename(
        columns={"name_acronym": "driver_code", "team_name": "team"}
    )
    key = key.assign(driver_number=key["driver_number"].astype(int).astype(str))
    return key.drop_duplicates("driver_number")


def attach_drivers(clips, drivers):
    """Driver code and team keyed on driver number."""
    return clips.merge(driver_key(drivers), on="driver_number", how="left", validate="many_to_one")


def nearest_partner(a, b):
    """For each clip in a, the nearest clip in b from the same driver and the signed offset in s."""
    left = a[["source_id", "driver_number", "t_msg_utc"]].copy()
    left["t_msg_utc"] = left["t_msg_utc"].dt.as_unit(TIME_UNIT)
    left = left.sort_values("t_msg_utc")
    if b.empty:
        return left.assign(partner_id=pd.NA, dt_s=float("nan"))[
            ["source_id", "driver_number", "partner_id", "dt_s"]
        ]
    right = b[["source_id", "driver_number", "t_msg_utc"]].rename(columns={"source_id": "partner_id"})
    right["t_msg_utc"] = right["t_msg_utc"].dt.as_unit(TIME_UNIT)
    right = right.assign(t_partner=right["t_msg_utc"]).sort_values("t_msg_utc")
    m = pd.merge_asof(left, right, on="t_msg_utc", by="driver_number", direction="nearest")
    m["dt_s"] = (m["t_partner"] - m["t_msg_utc"]).dt.total_seconds()
    return m[["source_id", "driver_number", "partner_id", "dt_s"]]


def mark_duplicates(clips, pairs, tol_s):
    """Set dup_of on OpenF1 clips that duplicate a Hugging Face clip within tol_s."""
    hit = pairs.loc[pairs["dt_s"].abs() <= tol_s, ["partner_id", "source_id"]]
    hit = hit.drop_duplicates("partner_id")
    mapping = dict(zip(hit["partner_id"], hit["source_id"]))
    dup_of = clips["source_id"].map(mapping).where(clips["source"] == "openf1")
    return clips.assign(dup_of=dup_of)


def lap1_offset_min(laps, date_start_utc):
    """Median over drivers of lap-1 date_start minus the session start (min), and the driver count."""
    if laps.empty or "date_start" not in laps.columns:
        return float("nan"), 0
    l1 = laps.loc[laps["lap_number"] == 1, "date_start"].dropna()
    if l1.empty:
        return float("nan"), 0
    t = to_utc(l1)
    off = (t - pd.Timestamp(date_start_utc).tz_convert("UTC")).dt.total_seconds() / 60.0
    return float(off.median()), int(len(off))


def best_classified_teams(result, drivers, k):
    """Teams of the k best-classified distinct teams, best first."""
    r = result.assign(driver_number=result["driver_number"].astype(int).astype(str))
    r = r.merge(driver_key(drivers), on="driver_number", how="left")
    r = r.assign(pos=pd.to_numeric(r["position"], errors="coerce")).sort_values("pos")
    return r["team"].dropna().drop_duplicates().head(k).tolist()
