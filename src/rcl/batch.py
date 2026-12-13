import hashlib
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

PART_COLUMNS = ["source_id", "ok", "error", "duration_s", "text", "n_tokens", "n_segments", "t_s",
                "done_utc"]


def _parts(parts_dir):
    return sorted(Path(parts_dir).glob("part-*.parquet"))


def done_ids(parts_dir):
    """Source ids already written in checkpoint parts."""
    parts = _parts(parts_dir)
    if not parts:
        return set()
    return set(pd.concat([pd.read_parquet(p, columns=["source_id"]) for p in parts])["source_id"])


def write_part(rows, parts_dir, tag):
    """Write one checkpoint part atomically."""
    d = Path(parts_dir)
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / f".{tag}.tmp"
    pd.DataFrame(rows, columns=PART_COLUMNS).to_parquet(tmp, index=False)
    tmp.replace(d / f"part-{tag}.parquet")


def read_parts(parts_dir):
    """All checkpoint parts as one table; raises on a clip written twice."""
    parts = _parts(parts_dir)
    if not parts:
        return pd.DataFrame(columns=PART_COLUMNS)
    df = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    dup = df["source_id"].duplicated()
    if dup.any():
        raise ValueError(f"{int(dup.sum())} clips written twice in {parts_dir}")
    return df


def tag_for(ids):
    """Stable part name for a batch of source ids."""
    return "openf1-" + hashlib.sha1("|".join(sorted(ids)).encode()).hexdigest()[:12]


def hf_row_groups(open_file, files, wanted):
    """Per row group holding wanted ids: (part tag, {id: mp3 bytes}), one row group in memory at a time."""
    for f in files:
        with open_file(f) as fh:
            pf = pq.ParquetFile(fh)
            for g in range(pf.metadata.num_row_groups):
                ids = pf.read_row_group(g, columns=["id"]).column("id").to_pylist()
                need = [i for i in ids if i in wanted]
                if not need:
                    continue
                t = pf.read_row_group(g, columns=["id", "audio"])
                t = t.filter(pc.is_in(t["id"], value_set=pa.array(need)))
                out = {}
                for row in t.to_pylist():
                    b = row["audio"].get("bytes") if row["audio"] else None
                    if not b:
                        raise ValueError(f"clip {row['id']} has no embedded audio bytes")
                    out[row["id"]] = b
                del t
                yield f"hf-{Path(f).stem}-{g:03d}", out


def table_sha256(df, cols):
    """SHA-256 of the given columns, rows sorted by source_id, as UTF-8 CSV."""
    d = df[cols].sort_values("source_id").reset_index(drop=True)
    return hashlib.sha256(d.to_csv(index=False).encode("utf-8")).hexdigest()
