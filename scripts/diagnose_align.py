import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from rcl import align, batch, coverage, wer

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "cache" / "openf1"
INTERIM = ROOT / "data" / "interim"
RESULTS = ROOT / "results"
TRANSCRIPT_SHA256 = "af2df60aeb719aa8b3de7af5906d3470637c3833e957c81e8f36e5f713f03997"

PHRASES = {
    "box (any form)": r"\bbox(?:ing|ed)?\b",
    "box box": r"\bbox box\b",
    "box this lap": r"\bbox this lap\b",
    "box now": r"\bbox now\b",
    "boxing this lap": r"\bboxing this lap\b",
    "box next lap": r"\bbox next lap\b",
    "box to": r"\bbox to\b",
    "box for": r"\bbox for\b",
    "box opposite": r"\bbox opposite\b",
    "dont box": r"\bdont box\b",
    "boxed": r"\bboxed\b",
    "pit this lap": r"\bpit this lap\b",
    "pit now": r"\bpit now\b",
    "in this lap": r"\bin this lap\b",
    "stay out": r"\bstay(?:ing)? out\b",
    "bucks": r"\bbucks?\b",
    "fox": r"\bfox\b",
    "books": r"\bbooks?\b",
}
SUBTYPES = {"box box": r"\bbox box\b", "box this lap": r"\bbox this lap\b", "box now": r"\bbox now\b"}


def main():
    t = pd.read_parquet(INTERIM / "transcripts_medium.parquet")
    if batch.table_sha256(t, ["source_id", "ok", "text", "n_tokens"]) != TRANSCRIPT_SHA256:
        sys.exit("STOP: transcript hash differs from the reference")
    m = pd.read_parquet(INTERIM / "messages_lap.parquet").merge(
        t[["source_id", "text"]], on="source_id", how="left", validate="one_to_one")
    m["norm"] = m["text"].fillna("").map(lambda x: " ".join(wer.normalise(x)))

    print("messages per season (all / with lap):")
    print(m.groupby("season").agg(all=("source_id", "size"), lapped=("lap", lambda s: int(s.notna().sum()))))

    print("\nmessages containing each phrase, by season:")
    seasons = sorted(m["season"].unique())
    rows = {k: [int(m.loc[m["season"] == s, "norm"].str.contains(p, regex=True).sum()) for s in seasons]
            for k, p in PHRASES.items()}
    print(pd.DataFrame(rows, index=seasons).T.assign(total=lambda d: d.sum(axis=1)))

    calls = m[m["is_call"]]
    print(f"\nimmediate calls: {len(calls)}, with lap: {int(calls['lap'].notna().sum())}")

    sessions = align.open_sessions(CACHE)
    pit = pd.concat([coverage.cached_get(CACHE, "pit", session_key=int(k)).assign(session_key=int(k))
                     for k in sessions["session_key"]], ignore_index=True)
    pits = align.pit_table(pit)
    lapped = calls[calls["lap"].notna()]
    near = align.nearest_pit(lapped, pits)
    fwd = align.forward_lag(lapped, pits, 3)

    print("\nper call subtype: n, dlap counts, forward lag median and IQR (s):")
    for name, p in SUBTYPES.items():
        ids = set(lapped.loc[lapped["norm"].str.contains(p, regex=True), "source_id"])
        nd = near[near["source_id"].isin(ids)]["dlap"].value_counts(dropna=False).sort_index()
        lag = fwd.loc[fwd["source_id"].isin(ids), "lag_s"].to_numpy()
        q = np.quantile(lag, [0.25, 0.5, 0.75]).round(1).tolist() if len(lag) else None
        print(f"  {name}: n={len(ids)}  dlap={ {str(k): int(v) for k, v in nd.items()} }  lag q25/med/q75={q}")

    print("\nforward lag sample: n, min, max, count below -120 s:")
    print(f"  {len(fwd)}, {fwd['lag_s'].min():.1f}, {fwd['lag_s'].max():.1f}, {int((fwd['lag_s'] < -120).sum())}")
    print("  ids below -120 s:", fwd.loc[fwd["lag_s"] < -120, ["source_id", "season", "session_key",
                                                                "dlap", "lag_s"]].to_dict("records"))

    r = json.loads((RESULTS / "align_lag.json").read_text())["report"]
    print("\nreport fields:")
    for k in ("n_messages", "dlap_counts", "lag_forward", "share_within_forward_0_1", "box_any_within"):
        print(f"  {k}: {r[k]}")
    for s, v in r["per_season"].items():
        print(f"  {s}: {v}")


if __name__ == "__main__":
    main()
