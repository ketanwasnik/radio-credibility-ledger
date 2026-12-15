import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from rcl import audio, batch, claims, lexicon, transcribe

ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data" / "interim"
RESULTS = ROOT / "results"
TRANSCRIPTS = INTERIM / "transcripts_medium.parquet"
MESSAGES = INTERIM / "messages_lap.parquet"
CLAIMS = INTERIM / "claims_lexicon.parquet"
CLIPS = INTERIM / "clips_all.parquet"
WER_SAMPLE = INTERIM / "wer_sample.parquet"
THROUGHPUT_CLIPS = RESULTS / "transcribe_throughput_per_clip.csv"
EXTRACT = RESULTS / "claims_extract.json"
AUDIO_CACHE = ROOT / "data" / "cache" / "audio"
LABEL_AUDIO = INTERIM / "claims_audio"
SAMPLE_OUT = INTERIM / "claims_sample.parquet"

TRANSCRIPT_SHA256 = "af2df60aeb719aa8b3de7af5906d3470637c3833e957c81e8f36e5f713f03997"
MESSAGES_SHA256 = "d658b48acc3f468cc16c61cdb76b739d88ae7a51f9aba55fe52d5b2e6f85dbbb"
SEED = 6211
N_HALF = 150
CAPS_H1 = {"A1": 40, "A2": 35, "A3": 15, "B": 30, "C": 15, "D": 15}  # ASSUMED: allocation, see pre-registration
OVERFLOW_H1 = ["B", "D"]
FLOOR_H2 = 15  # ASSUMED: minimum clips per 2026 stratum
RESERVE_CAPS = {"A1": 17, "A2": 17, "B": 16}  # ASSUMED: reserve allocation
CLAIM_COLS = list(lexicon.CATEGORIES)


def fetch(sample, revision):
    hf = sample.loc[sample["source"] == "hf", ["source_id", "audio_ref"]]
    out = {}
    if len(hf):
        opener = audio.hf_opener(revision)
        idx = audio.row_group_index(opener, audio.hf_parquet_files(revision))
        got = audio.audio_from_row_groups(opener, idx, hf["audio_ref"].tolist())
        out.update({sid: got[ref] for sid, ref in zip(hf["source_id"], hf["audio_ref"])})
    for _, r in sample[sample["source"] == "openf1"].iterrows():
        out[r["source_id"]] = audio.cached_url_bytes(r["audio_ref"], AUDIO_CACHE / "openf1")
    return out


def build_pool():
    t = pd.read_parquet(TRANSCRIPTS)
    if batch.table_sha256(t, ["source_id", "ok", "text", "n_tokens"]) != TRANSCRIPT_SHA256:
        sys.exit("STOP: transcript hash differs from the reference")
    m = pd.read_parquet(MESSAGES)
    if batch.table_sha256(m, ["source_id", "lap", "is_call", "is_box"]) != MESSAGES_SHA256:
        sys.exit("STOP: message-lap hash differs from the reference")
    c = pd.read_parquet(CLAIMS)
    ext = json.loads(EXTRACT.read_text())["report"]
    if batch.table_sha256(c, ["source_id"] + CLAIM_COLS) != ext["claims_sha256"]:
        sys.exit("STOP: claims table hash differs from results/claims_extract.json")
    if lexicon.spec_sha256() != ext["lexicon_sha256"]:
        sys.exit("STOP: lexicon differs from the one used for the claims table")

    wer_ids = set(pd.read_parquet(WER_SAMPLE)["source_id"])
    pool = m.merge(t[["source_id", "text"]], on="source_id", how="left", validate="one_to_one")
    pool = pool[~pool["source_id"].isin(wer_ids)].reset_index(drop=True)
    audio.assert_sealed(pool)
    norm = lexicon.normalised(pool["text"])
    f = lexicon.flags(norm)
    check = pool[["source_id"]].join(f[CLAIM_COLS]).merge(c[["source_id"] + CLAIM_COLS], on="source_id",
                                                           suffixes=("", "_t"))
    if any((check[k] != check[f"{k}_t"]).any() for k in CLAIM_COLS):
        sys.exit("STOP: lexicon flags differ from the claims table")
    pool["half"] = np.where(pool["season"] <= 2025, "H1", "H2")
    pool["stratum"] = lexicon.strata(norm, f).to_numpy()
    pool["key"] = pool["half"] + "|" + pool["stratum"]
    pool["has_lap"] = pool["lap"].notna()
    clips = pd.read_parquet(CLIPS, columns=["source_id", "source", "audio_ref"])
    pool = pool.drop(columns=["text", "source"], errors="ignore").merge(clips, on="source_id", how="left",
                                                                       validate="one_to_one")
    n_wer_overlap = int(m["source_id"].isin(wer_ids).sum())
    return pool, n_wer_overlap


def allocations(sizes):
    s1 = {h: sizes.get(f"H1|{h}", 0) for h in lexicon.STRATA}
    s2 = {h: sizes.get(f"H2|{h}", 0) for h in lexicon.STRATA}
    n1 = claims.allocate_caps(s1, CAPS_H1, OVERFLOW_H1)
    n2 = claims.allocate_floor_prop(s2, N_HALF, FLOOR_H2, list(lexicon.STRATA))
    main = {f"H1|{h}": v for h, v in n1.items()} | {f"H2|{h}": v for h, v in n2.items()}
    left = {h: s1[h] - n1[h] for h in RESERVE_CAPS}
    r = claims.allocate_caps(left, RESERVE_CAPS, list(RESERVE_CAPS))
    reserve = {f"H1|{h}": v for h, v in r.items()}
    return main, reserve


def main():
    if SAMPLE_OUT.exists():
        sys.exit(f"STOP: {SAMPLE_OUT} exists; the sample is drawn once")
    pool, n_wer_overlap = build_pool()
    sizes = pool["key"].value_counts().to_dict()
    n_main, n_res = allocations(sizes)
    ranked = claims.stratum_ranks(pool, "key", SEED)
    main_s = claims.take(ranked, "key", {k: 0 for k in n_main}, n_main)
    res_s = claims.take(ranked, "key", n_main, n_res)
    rng = np.random.default_rng(SEED)
    main_s = main_s.iloc[rng.permutation(len(main_s))].reset_index(drop=True)
    res_s = res_s.iloc[rng.permutation(len(res_s))].reset_index(drop=True)
    main_s = main_s.assign(lid=[f"L{k + 1:03d}" for k in range(len(main_s))], set="main")
    res_s = res_s.assign(lid=[f"S{k + 1:03d}" for k in range(len(res_s))], set="reserve")
    s = pd.concat([main_s, res_s], ignore_index=True)
    audio.assert_sealed(s)
    s["N_h"] = s["key"].map(sizes)
    s["n_main_h"] = s["key"].map(n_main).fillna(0).astype(int)
    s["n_reserve_h"] = s["key"].map(n_res).fillna(0).astype(int)

    revision = json.loads((RESULTS / "ingest_coverage.json").read_text())["provenance"]["hf_revision"]
    data = fetch(s, revision)
    dur = {}
    for sid, b in data.items():
        try:
            dur[sid] = len(transcribe.decode(b)) / transcribe.SAMPLE_RATE_HZ
        except Exception:
            dur[sid] = np.nan
    s["duration_s"] = s["source_id"].map(dur)
    s["usable"] = s["duration_s"].fillna(0) > 0
    LABEL_AUDIO.mkdir(parents=True, exist_ok=True)
    for _, r in s[s["usable"]].iterrows():
        (LABEL_AUDIO / f"{r['lid']}.mp3").write_bytes(data[r["source_id"]])

    cols = ["lid", "set", "usable", "source", "source_id", "season", "round", "session_key", "driver_number",
            "team", "lap", "has_lap", "half", "stratum", "key", "N_h", "n_main_h", "n_reserve_h", "duration_s"]
    s[cols].to_parquet(SAMPLE_OUT, index=False)
    seen = set(pd.read_csv(THROUGHPUT_CLIPS)["source_id"])
    summary = {
        "seed": SEED, "lexicon_version": lexicon.VERSION, "lexicon_sha256": lexicon.spec_sha256(),
        "pool_size": int(len(pool)), "excluded_wer_sample_clips": n_wer_overlap,
        "throughput_clips_in_sample": int(s["source_id"].isin(seen).sum()),
        "stratum_sizes": {k: int(v) for k, v in sorted(sizes.items())},
        "main_allocation": {k: int(v) for k, v in sorted(n_main.items())},
        "reserve_allocation": {k: int(v) for k, v in sorted(n_res.items())},
        "main_clips": int((s["set"] == "main").sum()), "reserve_clips": int((s["set"] == "reserve").sum()),
        "unusable": s.loc[~s["usable"], "lid"].tolist(),
        "main_with_lap": int(s.loc[s["set"] == "main", "has_lap"].sum()),
        "main_by_half": s[s["set"] == "main"]["half"].value_counts().sort_index().to_dict(),
        "audio_minutes_main": float(s.loc[s["set"] == "main", "duration_s"].sum() / 60.0),
    }
    (RESULTS / "claims_sample_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    d1 = len(summary["unusable"]) <= 1
    print(json.dumps({k: summary[k] for k in ("stratum_sizes", "main_allocation", "reserve_allocation",
                                              "main_by_half", "unusable", "audio_minutes_main")}, indent=2))
    print(f"D1 unusable clips {len(summary['unusable'])}  (None, 1)  {'PASS' if d1 else 'FAIL'}")


if __name__ == "__main__":
    main()
