import json
from pathlib import Path

import numpy as np
import pandas as pd

from rcl import audio, transcribe, wer

ROOT = Path(__file__).resolve().parents[1]
CLIPS = ROOT / "data" / "interim" / "clips_all.parquet"
AUDIO_CACHE = ROOT / "data" / "cache" / "audio"
WER_AUDIO = ROOT / "data" / "interim" / "wer_audio"
SAMPLE_OUT = ROOT / "data" / "interim" / "wer_sample.parquet"
RESULTS = ROOT / "results"
THROUGHPUT_CLIPS = RESULTS / "transcribe_throughput_per_clip.csv"
M0_RESULTS = RESULTS / "ingest_coverage.json"

N_MAIN = 100
N_RESERVE = 50
SEED = 4027


def fetch(sample, revision):
    hf = sample.loc[sample["source"] == "hf", "audio_ref"].tolist()
    out = {}
    if hf:
        opener = audio.hf_opener(revision)
        idx = audio.row_group_index(opener, audio.hf_parquet_files(revision))
        got = audio.audio_from_row_groups(opener, idx, hf)
        out.update({sid: got[ref] for sid, ref in zip(sample["source_id"], sample["audio_ref"]) if ref in got})
    for _, r in sample[sample["source"] == "openf1"].iterrows():
        out[r["source_id"]] = audio.cached_url_bytes(r["audio_ref"], AUDIO_CACHE / "openf1")
    return out


def main():
    if SAMPLE_OUT.exists():
        raise FileExistsError(f"{SAMPLE_OUT} exists; the sample is drawn once")
    WER_AUDIO.mkdir(parents=True, exist_ok=True)

    clips = pd.read_parquet(CLIPS)
    audio.assert_sealed(clips)
    kept = audio.kept_clips(clips)
    seen = set(pd.read_csv(THROUGHPUT_CLIPS)["source_id"])
    revision = json.loads(M0_RESULTS.read_text())["provenance"]["hf_revision"]

    main_s = wer.stratified_draw(kept, N_MAIN, SEED, exclude=seen)
    reserve = wer.stratified_draw(kept, N_RESERVE, SEED, exclude=seen | set(main_s["source_id"]))
    audio.assert_sealed(pd.concat([main_s, reserve]))

    rng = np.random.default_rng(SEED)
    main_s = main_s.iloc[rng.permutation(len(main_s))].reset_index(drop=True)
    reserve = reserve.iloc[rng.permutation(len(reserve))].reset_index(drop=True)
    main_s = main_s.assign(wid=[f"W{k + 1:03d}" for k in range(len(main_s))], set="main")
    reserve = reserve.assign(wid=[f"R{k + 1:03d}" for k in range(len(reserve))], set="reserve")
    s = pd.concat([main_s, reserve], ignore_index=True)

    data = fetch(s, revision)
    dur = {}
    for sid, b in data.items():
        try:
            dur[sid] = len(transcribe.decode(b)) / transcribe.SAMPLE_RATE_HZ
        except Exception:
            dur[sid] = np.nan
    s["duration_s"] = s["source_id"].map(dur)
    s["usable"] = s["duration_s"].fillna(0) > 0
    for _, r in s[s["usable"]].iterrows():
        (WER_AUDIO / f"{r['wid']}.mp3").write_bytes(data[r["source_id"]])

    cols = ["wid", "set", "usable", "source", "source_id", "season", "round", "driver_number", "team",
            "duration_s"]
    s[cols].to_parquet(SAMPLE_OUT, index=False)
    summary = {
        "seed": SEED,
        "excluded_throughput_clips": len(seen),
        "by_set_and_season": {k: g["season"].value_counts().sort_index().to_dict()
                              for k, g in s.groupby("set")},
        "unusable": s.loc[~s["usable"], "wid"].tolist(),
        "distinct_drivers_main": int(main_s["driver_number"].nunique()),
        "teams_main_2023_on": main_s.loc[main_s["season"] >= 2023, "team"].value_counts().to_dict(),
        "duration_s_main": dict(zip(["min", "median", "max"],
                                    np.nanquantile(s.loc[s["set"] == "main", "duration_s"],
                                                   [0, 0.5, 1]).tolist())),
        "audio_minutes_main": float(s.loc[s["set"] == "main", "duration_s"].sum() / 60.0),
    }
    (RESULTS / "wer_sample_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps({k: summary[k] for k in ("by_set_and_season", "unusable", "audio_minutes_main")},
                     indent=2, default=str))


if __name__ == "__main__":
    main()
