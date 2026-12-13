import argparse
import json
import platform
import resource
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rcl import audio, batch, ingest, transcribe

ROOT = Path(__file__).resolve().parents[1]
CLIPS = ROOT / "data" / "interim" / "clips_all.parquet"
AUDIO_CACHE = ROOT / "data" / "cache" / "audio"
INTERIM = ROOT / "data" / "interim"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
M0_RESULTS = RESULTS / "ingest_coverage.json"

OPENF1_BATCH = 200
WINDOW = 500
RAM_BUDGET_GB = 6.0  # ASSUMED: 8 GB unified memory less system share
SEASON_TAG = "2018-2025 history, R26 rounds 1-12"
SAMPLE_TAG = "broadcast radio sample"
HASH_COLUMNS = ["source_id", "ok", "text", "n_tokens"]

RATE_RANGE = (0.80, 1.33)  # ASSUMED: sustained-load factor on the throughput-test time
BRACKETS = {
    "F1": (6.3, 10.5),
    "F2": (None, 0.015),
    "F3": (0, 0),
    "F4": (None, 0.03),
    "F5": (None, 3.0),
    "F6": (0.80, None),
    "F7": (0, 0),
}


def within(cid, value):
    lo, hi = BRACKETS[cid]
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return False
    return (lo is None or value >= lo) and (hi is None or value <= hi)


def peak_rss_gb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e9 if sys.platform == "darwin" else r * 1024 / 1e9


def run_clip(model, sid, mp3, settings):
    row = {"source_id": sid, "ok": False, "error": "", "duration_s": np.nan, "text": "",
           "n_tokens": 0, "n_segments": 0, "t_s": np.nan}
    try:
        x = transcribe.decode(mp3)
        if len(x) == 0:
            raise ValueError("no samples")
        row["duration_s"] = len(x) / transcribe.SAMPLE_RATE_HZ
        row.update(transcribe.transcribe_one(model, x, settings), ok=True)
    except Exception as e:
        row["error"] = repr(e)[:200]
    row["done_utc"] = datetime.now(timezone.utc).isoformat()
    return row


def plot_validation(df, p1, path):
    d = df[df["ok"]].sort_values("done_utc").reset_index(drop=True)
    k = np.arange(len(d)) // WINDOW
    g = d.groupby(k).agg(n=("t_s", "size"), t=("t_s", "sum"))
    rate = 60.0 * g["n"] / g["t"]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot((g.index + 0.5) * WINDOW, rate, marker="o", ms=3, color="#4C72B0",
            label=f"full run, per {WINDOW} clips")
    ax.axhline(p1, color="k", ls="--", lw=1, label=f"throughput test {p1:.1f} clips/min")
    ax.axhspan(BRACKETS["F6"][0] * rate.iloc[: max(1, len(rate) // 4)].mean(), rate.max() * 1.05,
               color="0.92", zorder=0, label="within 80 % of first-quarter rate")
    ax.set_xlabel("Clips transcribed, in completion order (count)")
    ax.set_ylabel("Throughput (clips/min of transcription time)")
    ax.legend(fontsize=8)
    ax.set_title(f"Sustained throughput over the full run\nmeasured · {SEASON_TAG} · {SAMPLE_TAG}",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_engineering(df, path):
    g = df.groupby("season")
    seasons = [str(s) for s in g.size().index]
    ok = df[df["ok"]]
    dens = (ok["n_tokens"] / ok["duration_s"]).groupby(ok["season"]).median()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    ax1.bar(seasons, dens.reindex(g.size().index).values, color="#55A868")
    ax1.set_xlabel("Season")
    ax1.set_ylabel("Median tokens per second of audio")
    empty = g.apply(lambda x: ((x["ok"]) & (x["text"].str.len() == 0)).mean())
    fail = g.apply(lambda x: (~x["ok"]).mean())
    w = 0.4
    xs = np.arange(len(seasons))
    ax2.bar(xs - w / 2, 100 * empty.values, w, color="#4C72B0", label="empty transcript")
    ax2.bar(xs + w / 2, 100 * fail.values, w, color="#C44E52", label="decode or fetch failure")
    ax2.set_xticks(xs, seasons)
    ax2.set_xlabel("Season")
    ax2.set_ylabel("Share of clips (%)")
    ax2.legend(fontsize=8)
    fig.suptitle(f"Transcript content and losses by season\nmeasured · {SEASON_TAG} · {SAMPLE_TAG}",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="small", choices=["small", "medium"])
    ap.add_argument("--before-gate", action="store_true")
    args = ap.parse_args()
    model_name = args.model
    acc_path = RESULTS / f"transcribe_accuracy_{model_name}.json"
    gate_passed = acc_path.exists() and json.loads(acc_path.read_text())["gate_pass"]
    if not gate_passed and not (args.before_gate and model_name == "small" and not acc_path.exists()):
        raise SystemExit(f"{model_name} has not passed the accuracy gate")

    sfx = "" if model_name == "small" else f"_{model_name}"
    tp = json.loads((RESULTS / f"transcribe_throughput{sfx}.json").read_text())
    threads = tp["report"]["chosen_cpu_threads"]
    p1 = [c["value"] for c in tp["checks"] if c["id"] == "P1"][0]
    settings = dict(transcribe.SETTINGS, model=model_name)
    revision = json.loads(M0_RESULTS.read_text())["provenance"]["hf_revision"]
    parts = INTERIM / f"transcripts_parts_{model_name}"

    clips = pd.read_parquet(CLIPS)
    audio.assert_sealed(clips)
    kept = audio.kept_clips(clips)
    audio.assert_sealed(kept)
    test_h = len(kept) / p1 / 60.0
    BRACKETS["F1"] = (round(RATE_RANGE[0] * test_h, 1), round(RATE_RANGE[1] * test_h, 1))

    done = batch.done_ids(parts)
    print(f"{len(done)} of {len(kept)} clips already done")
    t0 = time.perf_counter()
    model = transcribe.load_model(threads, settings)

    hf_ids = set(kept.loc[kept["source"] == "hf", "source_id"]) - done
    if hf_ids:
        opener = audio.hf_opener(revision)
        for tag, amap in batch.hf_row_groups(opener, audio.hf_parquet_files(revision), hf_ids):
            batch.write_part([run_clip(model, sid, b, settings) for sid, b in amap.items()], parts, tag)
            done |= set(amap)
            print(f"{len(done)} of {len(kept)} clips done ({tag}, {(time.perf_counter() - t0) / 3600:.2f} h)")

    of = kept[(kept["source"] == "openf1") & ~kept["source_id"].isin(done)].sort_values("source_id")
    for k in range(0, len(of), OPENF1_BATCH):
        chunk = of.iloc[k:k + OPENF1_BATCH]
        rows = []
        for sid, url in zip(chunk["source_id"], chunk["audio_ref"]):
            try:
                mp3 = audio.cached_url_bytes(url, AUDIO_CACHE / "openf1")
            except Exception as e:
                rows.append({"source_id": sid, "ok": False, "error": "fetch: " + repr(e)[:190],
                             "duration_s": np.nan, "text": "", "n_tokens": 0, "n_segments": 0,
                             "t_s": np.nan, "done_utc": datetime.now(timezone.utc).isoformat()})
                continue
            rows.append(run_clip(model, sid, mp3, settings))
        batch.write_part(rows, parts, batch.tag_for(chunk["source_id"]))
        done |= set(chunk["source_id"])
        print(f"{len(done)} of {len(kept)} clips done (openf1, {(time.perf_counter() - t0) / 3600:.2f} h)")

    session_h = (time.perf_counter() - t0) / 3600
    df = batch.read_parts(parts)
    df = df.merge(kept[["source_id", "source", "season", "round", "session_key", "driver_number", "team",
                        "in_window"]], on="source_id", how="left", validate="one_to_one")
    ok = df[df["ok"]].sort_values("done_utc").reset_index(drop=True)
    q = max(1, len(ok) // 4)
    r_first = 60.0 * q / ok["t_s"].iloc[:q].sum()
    r_last = 60.0 * q / ok["t_s"].iloc[-q:].sum()
    fetch_fail = df["error"].str.startswith("fetch:")
    values = {
        "F1": float(ok["t_s"].sum() / 3600),
        "F2": float((~df["ok"] & ~fetch_fail).mean()),
        "F3": int(fetch_fail.sum()),
        "F4": float((ok["text"].str.len() == 0).sum() / max(len(ok), 1)),
        "F5": float(peak_rss_gb()),
        "F6": float(r_last / r_first),
        "F7": int(len(set(kept["source_id"]) - set(df["source_id"]))),
    }
    checks = [{"id": c, "value": v, "bracket": BRACKETS[c], "pass": bool(within(c, v))}
              for c, v in values.items()]
    ram_gate = {"peak_rss_gb": values["F5"], "budget_gb": RAM_BUDGET_GB,
                "pass": bool(values["F5"] <= RAM_BUDGET_GB)}

    out = INTERIM / f"transcripts_{model_name}.parquet"
    df.to_parquet(out, index=False)
    report = {
        "n_clips": int(len(kept)), "n_ok": int(len(ok)), "n_failed": int((~df["ok"]).sum()),
        "failures_first_10": df.loc[~df["ok"], ["source_id", "error"]].head(10).to_dict("records"),
        "by_season": df.groupby("season").agg(n=("source_id", "size"), ok=("ok", "sum")).to_dict("index"),
        "transcription_h": values["F1"], "last_session_wall_h": session_h,
        "rate_first_quarter": r_first, "rate_last_quarter": r_last, "throughput_test_rate": p1,
        "real_time_factor": float(ok["t_s"].sum() / ok["duration_s"].sum()),
        "tokens_per_clip_median": float(ok["n_tokens"].median()),
        "audio_h": float(ok["duration_s"].sum() / 3600),
        "transcripts_table": str(out.relative_to(ROOT)),
        "transcripts_sha256": batch.table_sha256(df, HASH_COLUMNS),
        "hash_columns": HASH_COLUMNS,
    }
    provenance = {
        "hf_dataset": ingest.HF_REPO, "hf_revision": revision, "openf1_base": ingest.OPENF1_BASE,
        "python_version": platform.python_version(), "pandas_version": pd.__version__,
        "faster_whisper_version": version("faster-whisper"), "ctranslate2_version": version("ctranslate2"),
        "av_version": version("av"), "whisper_settings": settings, "cpu_threads": threads,
        "accuracy_gate_passed_at_run": bool(gate_passed),
        "season_tag": SEASON_TAG, "sample": SAMPLE_TAG,
    }
    (RESULTS / f"transcribe_all_{model_name}.json").write_text(json.dumps(
        {"checks": checks, "ram_gate": ram_gate, "report": report, "provenance": provenance},
        indent=2, default=str))
    plot_validation(df, p1, FIGURES / f"transcribe_all_{model_name}_throughput.png")
    plot_engineering(df, FIGURES / f"transcribe_all_{model_name}_by_season.png")

    for c in checks:
        print(f"{c['id']:<3} {'PASS' if c['pass'] else 'FAIL'}  value={c['value']}  bracket={c['bracket']}")
    print(f"RAM {'PASS' if ram_gate['pass'] else 'FAIL'}  peak={values['F5']:.2f} GB  budget={RAM_BUDGET_GB} GB")
    print(f"transcripts sha256 {report['transcripts_sha256']}")
    print("ALL CHECKS PASS:", all(c["pass"] for c in checks) and ram_gate["pass"])


if __name__ == "__main__":
    main()
