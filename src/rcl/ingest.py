import pandas as pd
import pyarrow.parquet as pq
import requests
from huggingface_hub import HfApi, HfFileSystem

HF_REPO = "MikCil/f1-team-radio"
HF_META_COLUMNS = ["id", "racing_number", "race_id", "session_date", "message_timestamp"]
OPENF1_BASE = "https://api.openf1.org/v1"
HTTP_TIMEOUT_S = 30  # ASSUMED
SESSION_MATCH_TOL = pd.Timedelta(days=1)  # ASSUMED
CLIP_COLUMNS = ["source", "source_id", "driver_number", "t_msg_utc", "audio_ref"]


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


def openf1_get(endpoint, **params):
    """One OpenF1 endpoint as a DataFrame."""
    r = requests.get(f"{OPENF1_BASE}/{endpoint}", params=params, timeout=HTTP_TIMEOUT_S)
    r.raise_for_status()
    return pd.DataFrame(r.json())


def openf1_race_session(year, ref_date):
    """The single OpenF1 race session within one day of ref_date (UTC)."""
    s = openf1_get("sessions", year=year, session_name="Race")
    if s.empty:
        raise ValueError(f"no OpenF1 race sessions for {year}")
    s["date_start"] = pd.to_datetime(s["date_start"], utc=True, format="ISO8601")
    s["date_end"] = pd.to_datetime(s["date_end"], utc=True, format="ISO8601")
    ref = pd.Timestamp(ref_date)
    ref = ref.tz_localize("UTC") if ref.tzinfo is None else ref.tz_convert("UTC")
    hit = s[(s["date_start"] - ref).abs() <= SESSION_MATCH_TOL]
    if len(hit) != 1:
        raise ValueError(f"{len(hit)} OpenF1 race sessions within one day of {ref}")
    return hit.iloc[0]


def hf_race_clips(meta, race_id):
    """Clips of one race from the Hugging Face metadata, in the common clip schema."""
    m = meta[meta["race_id"] == race_id]
    return pd.DataFrame({
        "source": "hf",
        "source_id": m["id"].astype(str),
        "driver_number": m["racing_number"].astype(str).str.strip(),
        "t_msg_utc": pd.to_datetime(m["message_timestamp"], utc=True, format="ISO8601"),
        "audio_ref": m["id"].astype(str),
    }).reset_index(drop=True)


def openf1_clips(radio):
    """OpenF1 team_radio rows in the common clip schema."""
    if radio.empty:
        return pd.DataFrame(columns=CLIP_COLUMNS)
    return pd.DataFrame({
        "source": "openf1",
        "source_id": radio["recording_url"].astype(str),
        "driver_number": radio["driver_number"].astype(int).astype(str),
        "t_msg_utc": pd.to_datetime(radio["date"], utc=True, format="ISO8601"),
        "audio_ref": radio["recording_url"].astype(str),
    }).reset_index(drop=True)


def flag_window(clips, start, end, pre, post):
    """Mark clips inside [start - pre, end + post]."""
    t = clips["t_msg_utc"]
    return clips.assign(in_window=(t >= start - pre) & (t <= end + post))


def attach_drivers(clips, results):
    """Driver code and team from race results, keyed on driver number."""
    key = results[["DriverNumber", "Abbreviation", "TeamName"]].rename(
        columns={"DriverNumber": "driver_number", "Abbreviation": "driver_code", "TeamName": "team"}
    )
    key["driver_number"] = key["driver_number"].astype(str).str.strip()
    return clips.merge(key, on="driver_number", how="left", validate="many_to_one")


def nearest_partner(a, b):
    """For each clip in a, the nearest clip in b from the same driver and the signed offset in s."""
    left = a[["source_id", "driver_number", "t_msg_utc"]].sort_values("t_msg_utc")
    if b.empty:
        return left.assign(partner_id=pd.NA, dt_s=float("nan"))[
            ["source_id", "driver_number", "partner_id", "dt_s"]
        ]
    right = b[["source_id", "driver_number", "t_msg_utc"]].rename(columns={"source_id": "partner_id"})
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
    """Median over drivers of lap-1 LapStartDate minus the session start, in minutes."""
    l1 = pd.to_datetime(laps.loc[laps["LapNumber"] == 1, "LapStartDate"].dropna())
    if l1.dt.tz is not None:
        l1 = l1.dt.tz_convert("UTC").dt.tz_localize(None)
    start = pd.Timestamp(date_start_utc).tz_convert("UTC").tz_localize(None)
    return float(((l1 - start).dt.total_seconds() / 60.0).median())


def best_classified_teams(results, k):
    """Teams of the k best-classified distinct teams, best first."""
    r = results.assign(pos=pd.to_numeric(results["Position"], errors="coerce")).sort_values("pos")
    return r["TeamName"].drop_duplicates().head(k).tolist()
