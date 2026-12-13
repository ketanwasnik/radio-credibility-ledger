import hashlib
import time
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import requests
from huggingface_hub import HfApi, HfFileSystem

from rcl import ingest

SEALED_YEAR = 2026
LAST_OPEN_ROUND = 12


def assert_sealed(clips, year=SEALED_YEAR, last_round=LAST_OPEN_ROUND):
    """Raise if any clip of the sealed season lacks a round or lies after the last open round."""
    s = clips[clips["season"] == year]
    bad = s["round"].isna() | (s["round"] > last_round)
    if bad.any():
        raise ValueError(f"{int(bad.sum())} clips of {year} beyond round {last_round} or without a round")


def kept_clips(clips):
    """One row per distinct clip: duplicates of a Hugging Face clip removed."""
    return clips[clips["dup_of"].isna()].reset_index(drop=True)


def sample_clips(clips, n, seed):
    """Seeded simple random sample, independent of input row order."""
    return clips.sort_values("source_id").sample(n=n, random_state=seed).reset_index(drop=True)


def hf_parquet_files(revision, repo=ingest.HF_REPO):
    """Parquet files of the dataset revision, sorted."""
    return sorted(f for f in HfApi().list_repo_files(repo, repo_type="dataset", revision=revision)
                  if f.endswith(".parquet"))


def hf_opener(revision, repo=ingest.HF_REPO):
    """Callable opening a dataset file of the revision for random-access reads."""
    fs = HfFileSystem()
    return lambda f: fs.open(f"datasets/{repo}@{revision}/{f}", "rb")


def row_group_index(open_file, files):
    """File, row group, clip id and compressed audio bytes of the row group, read without audio."""
    frames = []
    for f in files:
        with open_file(f) as fh:
            pf = pq.ParquetFile(fh)
            for g in range(pf.metadata.num_row_groups):
                meta = pf.metadata.row_group(g)
                audio_b = sum(meta.column(j).total_compressed_size for j in range(meta.num_columns)
                              if meta.column(j).path_in_schema.startswith("audio"))
                ids = pf.read_row_group(g, columns=["id"]).column("id").to_pylist()
                frames.append(pd.DataFrame({"file": f, "row_group": g, "id": ids,
                                            "rg_audio_bytes": audio_b}))
    return pd.concat(frames, ignore_index=True)


def audio_from_row_groups(open_file, index, ids):
    """mp3 bytes per requested clip id, reading only the row groups that hold them."""
    want = index[index["id"].isin(set(ids))]
    missing = set(ids) - set(want["id"])
    if missing:
        raise KeyError(f"{len(missing)} clip ids not in the dataset index")
    out = {}
    for f, part in want.groupby("file"):
        with open_file(f) as fh:
            pf = pq.ParquetFile(fh)
            for g in sorted(part["row_group"].unique()):
                t = pf.read_row_group(int(g), columns=["id", "audio"])
                t = t.filter(pc.is_in(t["id"], value_set=pa.array(part["id"].tolist())))
                for row in t.to_pylist():
                    b = row["audio"].get("bytes") if row["audio"] else None
                    if not b:
                        raise ValueError(f"clip {row['id']} has no embedded audio bytes")
                    out[row["id"]] = b
                del t
    return out


def fetch_bytes(url):
    """Body of one URL, spaced and retried on HTTP 429 like the OpenF1 API calls."""
    for attempt in range(ingest.MAX_RETRIES + 1):
        gap = ingest.MIN_REQUEST_SPACING_S - (time.monotonic() - ingest._last_request_t[0])
        if gap > 0:
            time.sleep(gap)
        r = requests.get(url, timeout=ingest.HTTP_TIMEOUT_S)
        ingest._last_request_t[0] = time.monotonic()
        if r.status_code != 429:
            r.raise_for_status()
            return r.content
        if attempt < ingest.MAX_RETRIES:
            time.sleep(ingest._retry_wait_s(r, attempt))
    r.raise_for_status()


def cached_url_bytes(url, cache_dir):
    """Body of one URL through a local file cache keyed on the URL."""
    path = Path(cache_dir) / f"{hashlib.sha1(url.encode()).hexdigest()[:16]}.mp3"
    if path.exists():
        return path.read_bytes()
    b = fetch_bytes(url)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b)
    return b
