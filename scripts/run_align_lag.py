import json
import math
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rcl import align, audio, batch, coverage, ingest, wer

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "cache" / "openf1"
INTERIM = ROOT / "data" / "interim"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
TRANSCRIPTS = INTERIM / "transcripts_medium.parquet"
CLIPS = INTERIM / "clips_all.parquet"
OUT = INTERIM / "messages_lap.parquet"
FIRST_RUN = RESULTS / "align_lag_first_run.json"
QUANTILES = [0.05, 0.25, 0.5, 0.75, 0.95]

TRANSCRIPT_SHA256 = "af2df60aeb719aa8b3de7af5906d3470637c3833e957c81e8f36e5f713f03997"
HASH_COLS = ["source_id", "ok", "text", "n_tokens"]
OUT_HASH_COLS = ["source_id", "lap", "is_call", "is_box"]
LAP_TOL = 1  # ASSUMED
FORWARD_K = 3  # ASSUMED
MIN_CALLS = 50  # ASSUMED
N_BOOT = 2000
SEED = 5281
SEASON_TAG = "2023-2025 history, R26 rounds 1-12"
SAMPLE_TAG = "broadcast radio sample"

BRACKETS = {
    "L1": (0.90, None), "L1b": (0.90, None), "L2": (0.70, 0.97), "L3n": (MIN_CALLS, 600),
    "L3": (0.80, None), "L4": (-30.0, 90.0), "L5": (None, 0.25), "L6": (0.40, 0.90),
}
GATES = ("L1", "L3n", "L3")


def within(cid, value):
    lo, hi = BRACKETS[cid]
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return False
    return (lo is None or value >= lo) and (hi is None or value <= hi)


def load_messages():
    t = pd.read_parquet(TRANSCRIPTS)
    h = batch.table_sha256(t, HASH_COLS)
    if h != TRANSCRIPT_SHA256:
        sys.exit(f"STOP: transcript hash {h} differs from the reference")
    c = pd.read_parquet(CLIPS, columns=["source_id", "t_msg_utc"])
    m = t.merge(c, on="source_id", how="left", validate="one_to_one")
    m = m[m["ok"].astype(bool) & m["in_window"].astype(bool) & (m["season"] >= min(align.YEARS))
          & m["session_key"].notna()].reset_index(drop=True)
    audio.assert_sealed(m)
    m["session_key"] = m["session_key"].astype("Int64")
    m["t_msg_utc"] = m["t_msg_utc"].dt.as_unit(ingest.TIME_UNIT)
    return m, h


def fetch(sessions):
    laps, pits = [], []
    for key in sessions["session_key"].astype(int):
        lp = coverage.cached_get(CACHE, "laps", session_key=key)
        if len(lp):
            laps.append(lp.assign(session_key=key))
        p = coverage.cached_get(CACHE, "pit", session_key=key)
        if len(p):
            pits.append(p.assign(session_key=key))
    return pd.concat(laps, ignore_index=True), pd.concat(pits, ignore_index=True)


def lag_stats(x):
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return {"n": 0, "median_s": None, "q25_s": None, "q75_s": None}
    q = np.quantile(x, [0.25, 0.5, 0.75])
    return {"n": int(len(x)), "median_s": float(q[1]), "q25_s": float(q[0]), "q75_s": float(q[2])}


def plot_validation(has_out, path):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bins = np.arange(-10, 60, 1)
    ax.hist(-has_out["out_start_minus_pit_s"], bins=bins, color="#4C72B0", alpha=0.8,
            label="pit.date - out-lap start")
    ax.hist(has_out["lane_duration"], bins=bins, color="#DD8452", alpha=0.6, label="lane_duration")
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Pit stops (count)")
    ax.set_title(f"Pit record time after the out-lap start vs pit-lane time, n={len(has_out)} stops\n"
                 f"measured · {SEASON_TAG} · {SAMPLE_TAG}", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_engineering(near, path):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.5), gridspec_kw={"width_ratios": [1, 1.4]})
    d = near["dlap"].astype("float").fillna(99)
    order = sorted(d.unique())
    a1.bar([("no stop" if x == 99 else f"{x:+.0f}") for x in order], [int((d == x).sum()) for x in order],
           color="#4C72B0")
    a1.set_xlabel("Pit lap - message lap")
    a1.set_ylabel("Immediate box calls (count)")
    hit = near[(near["dlap"].abs() <= LAP_TOL).fillna(False).astype(bool)]
    colours = {2023: "#4C72B0", 2024: "#55A868", 2025: "#C44E52", 2026: "#8172B2"}
    jit = np.random.default_rng(SEED).uniform(-0.15, 0.15, len(hit))
    for s in sorted(hit["season"].unique()):
        sel = (hit["season"] == s).to_numpy()
        a2.scatter(hit["dlap"].astype(float).to_numpy()[sel] + jit[sel], hit["lag_entry_s"].to_numpy()[sel],
                   s=18, color=colours.get(int(s), "0.5"), label=f"{s}{' R1-12' if s == 2026 else ''}")
    a2.axhline(0, color="k", lw=0.8)
    a2.set_xticks([-1, 0, 1])
    a2.set_xlabel("Pit lap - message lap")
    a2.set_ylabel("Pit-lane entry time - message time (s)")
    a2.legend(fontsize=8)
    fig.suptitle(f"Immediate box calls: lap offset and lag to pit-lane entry, n={len(near)}\n"
                 f"measured · {SEASON_TAG} · {SAMPLE_TAG}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _same(a, b):
    if a is None or b is None:
        return a is None and b is None
    return math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=1e-9)


def reproduces(values, msg_hash):
    current = RESULTS / "align_lag.json"
    if not FIRST_RUN.exists():
        if not current.exists():
            return None
        FIRST_RUN.write_text(current.read_text())
    prev = json.loads(FIRST_RUN.read_text())
    same = all(_same(ch["value"], values[ch["id"]]) for ch in prev["checks"])
    return bool(same and prev["report"]["messages_lap_sha256"] == msg_hash)


def main():
    msgs, t_hash = load_messages()
    sessions = align.open_sessions(CACHE)
    unknown = set(msgs["session_key"].dropna().astype(int)) - set(sessions["session_key"].astype(int))
    if unknown:
        sys.exit(f"STOP: {len(unknown)} message sessions not among the open race sessions")
    query_utc = datetime.now(timezone.utc).isoformat()
    laps, pit = fetch(sessions)
    windows = align.lap_windows(laps)
    pits = align.pit_table(pit)
    sem = align.pit_semantics(pits, windows)
    has_out = sem[sem["has_out_lap"]]

    msgs = align.assign_laps(align.text_flags(msgs), windows)
    calls = msgs[msgs["is_call"] & msgs["lap"].notna()]
    near = align.nearest_pit(calls, pits)
    k, n = align.within_share(near, LAP_TOL)
    hit = near[(near["dlap"].abs() <= LAP_TOL).fillna(False).astype(bool)]
    fwd = align.forward_lag(calls, pits, FORWARD_K)
    box = msgs[msgs["is_box"] & msgs["lap"].notna()]
    kb, nb = align.within_share(align.nearest_pit(box, pits), LAP_TOL)

    values = {
        "L1": float(has_out["out_lap_flag"].mean()) if len(has_out) else float("nan"),
        "L1b": float(has_out["date_in_lap"].mean()) if len(has_out) else float("nan"),
        "L2": float(msgs["lap"].notna().mean()),
        "L3n": n,
        "L3": k / n if n else float("nan"),
        "L4": lag_stats(fwd["lag_s"])["median_s"],
        "L5": float((hit["lag_s"] < 0).mean()) if len(hit) else float("nan"),
        "L6": kb / nb if nb else float("nan"),
    }
    checks = [{"id": c, "value": v, "bracket": list(BRACKETS[c]), "pass": within(c, v)}
              for c, v in values.items()]
    gate_pass = all(ch["pass"] for ch in checks if ch["id"] in GATES)

    fwd = fwd.assign(period=fwd["season"].map(align.PERIODS))
    diff = None
    if fwd["period"].nunique() == 2:
        p, lo, hi = align.cluster_bootstrap_median_diff(
            fwd["lag_s"], fwd["period"], fwd["session_key"], "2023-2024", "2025-2026", N_BOOT, SEED)
        diff = {"median_2025_2026_minus_2023_2024_s": p, "ci90_s": [lo, hi], "per_period": not lo <= 0 <= hi}
    near_all = near.assign(within=(near["dlap"].abs() <= LAP_TOL).fillna(False).astype(bool))
    per_season = {int(s): {"n_calls": int(len(g)), "share_within": float(g["within"].mean()),
                           **lag_stats(fwd.loc[fwd["season"] == s, "lag_s"])}
                  for s, g in near_all.groupby("season")}
    report = {
        "transcript_sha256": t_hash,
        "n_messages": int(len(msgs)), "n_sessions": int(len(sessions)),
        "n_sessions_with_laps": int(windows["session_key"].nunique()),
        "n_pit_entries": int(len(pits)), "n_pit_entries_with_out_lap": int(len(has_out)),
        "out_start_minus_pit_s_median": float(has_out["out_start_minus_pit_s"].median()),
        "gate_wilson90": list(wer.wilson(k, n)),
        "dlap_counts": near["dlap"].value_counts(dropna=False).sort_index().rename(str).to_dict(),
        "lag_forward": lag_stats(fwd["lag_s"]),
        "share_within_forward_0_1": float(((near["dlap"] >= 0) & (near["dlap"] <= 1)).fillna(False).mean()),
        "period_difference": diff, "per_season": per_season,
        "box_any_within": [kb, nb], "gate_pass": gate_pass,
        "pit_timing_quantiles": {
            "pit_date_minus_out_lap_start_s": (-has_out["out_start_minus_pit_s"]).quantile(QUANTILES).round(2).to_dict(),
            "lane_duration_s": has_out["lane_duration"].quantile(QUANTILES).round(2).to_dict(),
            "share_pit_date_after_out_lap_start": float((has_out["out_start_minus_pit_s"] < 0).mean()),
        },
        "lag_entry_within": lag_stats(hit["lag_entry_s"].dropna()),
        "lag_entry_by_dlap": {str(d): lag_stats(g["lag_entry_s"].dropna()) for d, g in hit.groupby("dlap")},
        "share_within_stamped_after_entry": float((hit["lag_entry_s"] < 0).mean()) if len(hit) else None,
    }
    out = msgs[["source_id", "source", "season", "round", "session_key", "driver_number", "team",
                "t_msg_utc", "lap", "is_call", "is_box"]]
    out.to_parquet(OUT, index=False)
    report["messages_lap_sha256"] = batch.table_sha256(out, OUT_HASH_COLS)
    report["reproduces_first_run"] = reproduces(values, report["messages_lap_sha256"])
    provenance = {
        "hf_revision": json.loads((RESULTS / "ingest_coverage.json").read_text())["provenance"]["hf_revision"],
        "openf1_base": ingest.OPENF1_BASE, "query_utc": query_utc, "cache": str(CACHE.relative_to(ROOT)),
        "python_version": platform.python_version(), "pandas_version": pd.__version__,
        "transcriber": "faster-whisper medium, frozen settings", "call_pattern": align.CALL_PATTERN,
        "box_pattern": align.BOX_PATTERN, "seed": SEED, "n_boot": N_BOOT,
        "season_tag": SEASON_TAG, "sample_tag": SAMPLE_TAG,
    }
    (RESULTS / "align_lag.json").write_text(json.dumps(
        {"checks": checks, "report": report, "provenance": provenance}, indent=2, default=str))
    near_all[["source_id", "season", "session_key", "driver_number", "lap", "pit_lap", "dlap", "lag_s", "lag_entry_s",
              "within"]].to_csv(RESULTS / "align_lag_calls.csv", index=False)
    plot_validation(has_out, FIGURES / "align_pit_timing.png")
    if len(near_all):
        plot_engineering(near_all, FIGURES / "align_calls_offset_lag.png")

    for ch in checks:
        print(f"{ch['id']:4s} {ch['value']!s:>22.22s}  {ch['bracket']}  {'PASS' if ch['pass'] else 'FAIL'}")
    print(f"gate 90% Wilson {report['gate_wilson90']}")
    print(f"period difference {diff}")
    print(f"pit timing {report['pit_timing_quantiles']}")
    print(f"lag to pit-lane entry, calls within tolerance {report['lag_entry_within']}")
    print(f"lag to pit-lane entry by lap offset {report['lag_entry_by_dlap']}")
    print(f"share stamped after pit-lane entry {report['share_within_stamped_after_entry']}")
    print(f"reproduces first run {report['reproduces_first_run']}")
    print("GATE PASS: continue to M3" if gate_pass else "GATE FAIL: STOP, investigate before M3")


if __name__ == "__main__":
    main()
