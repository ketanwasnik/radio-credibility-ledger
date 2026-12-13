import argparse
import gc
import json
import os
import platform
import resource
import sys
import time
from importlib.metadata import version
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rcl import audio, ingest, transcribe

ROOT = Path(__file__).resolve().parents[1]
CLIPS = ROOT / "data" / "interim" / "clips_all.parquet"
AUDIO_CACHE = ROOT / "data" / "cache" / "audio"
INTERIM = ROOT / "data" / "interim"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
M0_RESULTS = RESULTS / "ingest_coverage.json"

N_SAMPLE = 200
N_WARMUP = 2
N_SWEEP = 30
SWEEP_THREADS = (2, 4, 6)
N_PROBE = 5
SEED = 7193
THREAD_TIE_TOL = 0.05  # ASSUMED
RAM_BUDGET_GB = 6.0  # ASSUMED: 8 GB unified memory less system share
SEASON_TAG = "2018-2025 history, R26 rounds 1-12"
SAMPLE_TAG = "broadcast radio sample"

BRACKETS_BY_MODEL = {
    "small": {
        "P1": (3.4, 20.1),
        "P2": (0.50, 0.92),
        "P3": (0.8, 3.0),
        "P4": (0.75, 1.70),
        "P5": (None, 0.05),
        "P6": (None, 1),
        "P7": (0, 0),
        "P8": (None, 0.10),
    },
    "medium": {
        "P1": (7.6, 13.6),
        "P2": (0.55, 0.85),
        "P3": (1.5, 4.0),
        "P4": (1.15, 1.70),
        "P5": (None, 0.05),
        "P6": (None, 1),
        "P7": (0, 0),
        "P8": (None, 0.10),
    },
}
BRACKETS = {}


def within(cid, value):
    lo, hi = BRACKETS[cid]
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return False
    return (lo is None or value >= lo) and (hi is None or value <= hi)


def peak_rss_gb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e9 if sys.platform == "darwin" else r * 1024 / 1e9


def gather_audio(sample, revision):
    hf_ids = sample.loc[sample["source"] == "hf", "audio_ref"].tolist()
    cache_hf = AUDIO_CACHE / "hf"
    have = {i: (cache_hf / f"{i}.mp3").read_bytes() for i in hf_ids if (cache_hf / f"{i}.mp3").exists()}
    need = [i for i in hf_ids if i not in have]
    stats = {"hf_cached": len(have), "hf_fetched": len(need)}
    if need:
        opener = audio.hf_opener(revision)
        idx = audio.row_group_index(opener, audio.hf_parquet_files(revision))
        got = audio.audio_from_row_groups(opener, idx, need)
        cache_hf.mkdir(parents=True, exist_ok=True)
        for i, b in got.items():
            (cache_hf / f"{i}.mp3").write_bytes(b)
        have.update(got)
        rg = idx.drop_duplicates(["file", "row_group"])
        touched = idx[idx["id"].isin(need)].drop_duplicates(["file", "row_group"])
        stats.update({
            "hf_parquet_files": int(idx["file"].nunique()),
            "hf_row_groups": int(len(rg)),
            "hf_rows_per_row_group_median": float(idx.groupby(["file", "row_group"]).size().median()),
            "hf_audio_gb_total_compressed": float(rg["rg_audio_bytes"].sum() / 1e9),
            "hf_row_groups_touched": int(len(touched)),
            "hf_audio_gb_touched_compressed": float(touched["rg_audio_bytes"].sum() / 1e9),
        })
    data, failures = {}, []
    for _, r in sample.iterrows():
        if r["source"] == "hf":
            data[r["source_id"]] = have[r["audio_ref"]]
            continue
        try:
            data[r["source_id"]] = audio.cached_url_bytes(r["audio_ref"], AUDIO_CACHE / "openf1")
        except Exception as e:
            failures.append({"source_id": r["source_id"], "error": repr(e)[:200]})
    return data, failures, stats


def decode_all(sample, data):
    rows, samples = [], {}
    for sid in sample["source_id"]:
        if sid not in data:
            continue
        t0 = time.perf_counter()
        try:
            x = transcribe.decode(data[sid])
            ok = len(x) > 0
        except Exception:
            x, ok = None, False
        rows.append({"source_id": sid, "decoded": ok, "t_decode_s": time.perf_counter() - t0,
                     "duration_s": len(x) / transcribe.SAMPLE_RATE_HZ if ok else np.nan})
        if ok:
            samples[sid] = x
    return pd.DataFrame(rows), samples


def timed_rate(model, ids, samples, settings):
    t = sum(transcribe.transcribe_one(model, samples[i], settings)["t_s"] for i in ids)
    return 60.0 * len(ids) / t


def plot_validation(df, a, b, model_name, path):
    one = df[df["n_windows"] == 1]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    ax1.scatter(one["n_tokens"], one["t_s"], s=12, color="#4C72B0", label="single-window clips")
    multi = df[df["n_windows"] > 1]
    if len(multi):
        ax1.scatter(multi["n_tokens"], multi["t_s"], s=16, marker="x", color="#C44E52",
                    label="multi-window clips")
    n = np.linspace(0, max(df["n_tokens"].max(), 1), 50)
    ax1.plot(n, a + b * n, color="k", lw=1.2, label=f"fit: {a:.2f} s + {b * 1e3:.1f} ms/token")
    ax1.set_xlabel("Decoded tokens per clip (count)")
    ax1.set_ylabel("Transcription wall time per clip (s)")
    ax1.legend(fontsize=8)
    ax2.hist(df["duration_s"], bins=40, color="#55A868")
    ax2.axvline(transcribe.WINDOW_S, color="k", ls="--", lw=1, label="30 s encoder window")
    ax2.set_xlabel("Clip duration (s)")
    ax2.set_ylabel("Clips (count)")
    ax2.legend(fontsize=8)
    fig.suptitle(f"Per-clip cost structure, faster-whisper {model_name} int8 CPU\n"
                 f"measured · {SEASON_TAG} · {SAMPLE_TAG}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_engineering(rates, chosen, n_full, model_name, path):
    th = sorted(rates)
    r = [rates[t] for t in th]
    lo, hi = BRACKETS["P1"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    ax1.bar([str(t) for t in th], r, color=["#C44E52" if t == chosen else "#4C72B0" for t in th])
    ax1.axhspan(lo, hi, color="0.85", zorder=0, label=f"pre-registered bracket {lo}-{hi}")
    ax1.set_xlabel("cpu_threads (red = chosen)")
    ax1.set_ylabel("Throughput (clips/min)")
    ax1.legend(fontsize=8)
    ax2.bar([str(t) for t in th], [n_full / x / 60.0 for x in r],
            color=["#C44E52" if t == chosen else "#4C72B0" for t in th])
    ax2.set_xlabel("cpu_threads (red = chosen)")
    ax2.set_ylabel(f"Projected full run, {n_full} clips (h)")
    fig.suptitle(f"Thread sweep ({N_SWEEP} clips each) and full-run projection, {model_name}\n"
                 f"measured · {SEASON_TAG} · {SAMPLE_TAG}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="small", choices=list(BRACKETS_BY_MODEL))
    model_name = ap.parse_args().model
    BRACKETS.update(BRACKETS_BY_MODEL[model_name])
    settings = dict(transcribe.SETTINGS, model=model_name)
    sfx = "" if model_name == "small" else f"_{model_name}"
    for d in (AUDIO_CACHE, INTERIM, RESULTS, FIGURES):
        d.mkdir(parents=True, exist_ok=True)

    clips = pd.read_parquet(CLIPS)
    audio.assert_sealed(clips)
    kept = audio.kept_clips(clips)
    revision = json.loads(M0_RESULTS.read_text())["provenance"]["hf_revision"]

    sample = audio.sample_clips(kept, N_SAMPLE, SEED)
    pool = kept[(kept["season"] == audio.SEALED_YEAR) & ~kept["source_id"].isin(sample["source_id"])]
    probe = audio.sample_clips(pool, min(N_PROBE, len(pool)), SEED)
    audio.assert_sealed(pd.concat([sample, probe]))

    t0 = time.perf_counter()
    data, failures, fetch_stats = gather_audio(sample, revision)
    probe_data, probe_failures, _ = gather_audio(probe, revision)
    fetch_s = time.perf_counter() - t0
    fetch_failures_sample = len(failures)

    dec, samples = decode_all(sample, data)
    probe_dec, _ = decode_all(probe, probe_data)
    df = sample[["source_id", "source", "season"]].merge(dec, on="source_id", how="left")
    df["decoded"] = df["decoded"].fillna(False).astype(bool)
    ok_ids = df.loc[df["decoded"], "source_id"].tolist()
    warm, sweep_ids = ok_ids[:N_WARMUP], ok_ids[N_WARMUP:N_WARMUP + N_SWEEP]

    rates = {}
    for th in SWEEP_THREADS:
        m = transcribe.load_model(th, settings)
        for i in warm:
            transcribe.transcribe_one(m, samples[i], settings)
        rates[th] = timed_rate(m, sweep_ids, samples, settings)
        print(f"sweep cpu_threads={th}: {rates[th]:.2f} clips/min")
        del m
        gc.collect()
    chosen = transcribe.choose_threads(rates, THREAD_TIE_TOL)

    t0 = time.perf_counter()
    model = transcribe.load_model(chosen, settings)
    load_s = time.perf_counter() - t0
    for i in warm:
        transcribe.transcribe_one(model, samples[i], settings)
    out = []
    for k, i in enumerate(ok_ids):
        out.append({"source_id": i, **transcribe.transcribe_one(model, samples[i], settings)})
        if (k + 1) % 25 == 0:
            print(f"main run: {k + 1}/{len(ok_ids)} clips")
    tr = pd.DataFrame(out)
    df = df.merge(tr, on="source_id", how="left")
    run = df[df["decoded"]].copy()
    run["n_windows"] = transcribe.n_windows(run["duration_s"])
    run["empty"] = run["text"].fillna("").str.len() == 0

    one = run[run["n_windows"] == 1]
    a, b, r2 = transcribe.fit_fixed_cost(one["n_tokens"], one["t_s"])
    clips_per_min = 60.0 * len(run) / run["t_s"].sum()
    n_full = int(len(kept))
    values = {
        "P1": float(clips_per_min),
        "P2": float(a / one["t_s"].median()),
        "P3": float(peak_rss_gb()),
        "P4": float(rates[max(SWEEP_THREADS)] / rates[min(SWEEP_THREADS)]),
        "P5": float((run["duration_s"] > transcribe.WINDOW_S).mean()),
        "P6": int((~df["decoded"]).sum() - fetch_failures_sample),
        "P7": int(len(probe_failures)),
        "P8": float(run["empty"].mean()),
    }
    checks = [{"id": c, "value": v, "bracket": BRACKETS[c], "pass": bool(within(c, v))}
              for c, v in values.items()]
    ram_gate = {"peak_rss_gb": values["P3"], "budget_gb": RAM_BUDGET_GB,
                "pass": bool(values["P3"] <= RAM_BUDGET_GB)}

    report = {
        "n_sample": int(len(sample)),
        "n_transcribed": int(len(run)),
        "sample_by_source": sample["source"].value_counts().to_dict(),
        "sample_by_season": sample["season"].value_counts().sort_index().to_dict(),
        "fetch_failures_sample": failures,
        "probe_2026": {"n": int(len(probe)), "failures": probe_failures,
                       "decoded": int(probe_dec["decoded"].sum()) if len(probe_dec) else 0,
                       "duration_s": probe_dec["duration_s"].round(2).tolist() if len(probe_dec) else []},
        "fetch_stats": fetch_stats,
        "fetch_wall_s": fetch_s,
        "sweep_clips_per_min": {str(k): v for k, v in rates.items()},
        "chosen_cpu_threads": int(chosen),
        "model_load_s": load_s,
        "real_time_factor": float(run["t_s"].sum() / run["duration_s"].sum()),
        "per_clip_time_s": dict(zip(["q10", "median", "q90"],
                                    np.quantile(run["t_s"], [0.1, 0.5, 0.9]).tolist())),
        "duration_s": dict(zip(["min", "q10", "median", "q90", "max"],
                               np.quantile(run["duration_s"], [0, 0.1, 0.5, 0.9, 1]).tolist())),
        "tokens_per_clip": dict(zip(["q10", "median", "q90"],
                                    np.quantile(run["n_tokens"], [0.1, 0.5, 0.9]).tolist())),
        "fixed_cost_fit_single_window": {"a_s": a, "b_s_per_token": b, "r2": r2, "n": int(len(one))},
        "decode_ms_median": float(run["t_decode_s"].median() * 1e3),
        "n_full_run_clips": n_full,
        "projected_full_run_h": float(n_full / clips_per_min / 60.0),
    }
    provenance = {
        "hf_dataset": ingest.HF_REPO,
        "hf_revision": revision,
        "openf1_base": ingest.OPENF1_BASE,
        "audio_cache": "data/cache/audio",
        "clip_table": "data/interim/clips_all.parquet",
        "python_version": platform.python_version(),
        "pandas_version": pd.__version__,
        "faster_whisper_version": version("faster-whisper"),
        "ctranslate2_version": version("ctranslate2"),
        "av_version": version("av"),
        "machine": platform.machine(),
        "platform": platform.platform(),
        "logical_cpus": os.cpu_count(),
        "whisper_settings": settings,
        "seed": SEED,
        "season_tag": SEASON_TAG,
        "sample": SAMPLE_TAG,
    }

    run.to_parquet(INTERIM / f"throughput_sample_transcripts{sfx}.parquet", index=False)
    run.drop(columns=["text"]).to_csv(RESULTS / f"transcribe_throughput{sfx}_per_clip.csv", index=False)
    (RESULTS / f"transcribe_throughput{sfx}.json").write_text(json.dumps(
        {"checks": checks, "ram_gate": ram_gate, "report": report, "provenance": provenance},
        indent=2, default=str))
    plot_validation(run, a, b, model_name, FIGURES / f"transcribe_throughput{sfx}_cost_structure.png")
    plot_engineering(rates, chosen, n_full, model_name, FIGURES / f"transcribe_throughput{sfx}_threads.png")

    for c in checks:
        print(f"{c['id']:<3} {'PASS' if c['pass'] else 'FAIL'}  value={c['value']}  bracket={c['bracket']}")
    print(f"RAM {'PASS' if ram_gate['pass'] else 'FAIL'}  peak={values['P3']:.2f} GB  budget={RAM_BUDGET_GB} GB")
    print(f"chosen cpu_threads={chosen}  RTF={report['real_time_factor']:.3f}  "
          f"projected full run={report['projected_full_run_h']:.1f} h for {n_full} clips")
    print("ALL CHECKS PASS:", all(c["pass"] for c in checks) and ram_gate["pass"])


if __name__ == "__main__":
    main()
