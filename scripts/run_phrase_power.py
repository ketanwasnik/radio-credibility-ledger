import json
import platform
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rcl import align, audio, batch, coverage, lexicon, phrases

ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data" / "interim"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
CACHE = ROOT / "data" / "cache" / "openf1"
TRANSCRIPTS = INTERIM / "transcripts_medium.parquet"
MESSAGES = INTERIM / "messages_lap.parquet"
OUT = RESULTS / "phrase_power.json"
FIG = FIGURES / "phrase_power_detection.png"

TRANSCRIPT_SHA256 = "af2df60aeb719aa8b3de7af5906d3470637c3833e957c81e8f36e5f713f03997"
MESSAGES_SHA256 = "d658b48acc3f468cc16c61cdb76b739d88ae7a51f9aba55fe52d5b2e6f85dbbb"
DISCOVERY_SEASONS = (2023, 2024, 2025)
WINDOW = (-1, 3)  # ASSUMED: merged pit-claim window, laps relative to the message lap
TAIL_LAPS = 3  # ASSUMED: final laps excluded, as in the outcome rules
NMAX = 4  # ASSUMED: longest n-gram
MIN_MSGS = 5  # ASSUMED: candidate floor per team, 2023-2025 pooled
Q = 0.10  # ASSUMED: false discovery rate
SEED = 8123
REPS = 200
GRID_N = (3, 5, 8, 12, 20)
GRID_H = (None, 0.5, 0.75, 1.0)
BRACKETS = {"B0": (0.10, 0.45), "P1": (0.80, None), "P2": (0.0, 0.0), "P3": (None, 0.10)}
SEASON_TAG = "2023-2025 history"
SAMPLE_TAG = "broadcast radio sample"


def within(cid, v):
    lo, hi = BRACKETS[cid]
    return np.isfinite(v) and (lo is None or v >= lo) and (hi is None or v <= hi)


def load():
    t = pd.read_parquet(TRANSCRIPTS)
    if batch.table_sha256(t, ["source_id", "ok", "text", "n_tokens"]) != TRANSCRIPT_SHA256:
        sys.exit("STOP: transcript hash differs from the reference")
    msgs = pd.read_parquet(MESSAGES)
    if batch.table_sha256(msgs, ["source_id", "lap", "is_call", "is_box"]) != MESSAGES_SHA256:
        sys.exit("STOP: message-lap hash differs from the reference")
    audio.assert_sealed(msgs)
    msgs = msgs[msgs["season"].isin(DISCOVERY_SEASONS)]
    msgs = msgs.merge(t[["source_id", "text"]], on="source_id", how="left", validate="one_to_one")
    sessions = align.open_sessions(CACHE)
    sessions = sessions[sessions["session_key"].isin(msgs["session_key"].dropna().astype(int))]
    laps, pits = [], []
    for key in sessions["session_key"].astype(int):
        lp = coverage.cached_get(CACHE, "laps", session_key=key)
        if len(lp):
            laps.append(lp.assign(session_key=key))
        p = coverage.cached_get(CACHE, "pit", session_key=key)
        if len(p):
            pits.append(p.assign(session_key=key))
    windows = align.lap_windows(pd.concat(laps, ignore_index=True))
    pit = align.pit_table(pd.concat(pits, ignore_index=True))
    return msgs, windows, pit


def plant_test(m, ids, totals):
    sel = m[m["source_id"].isin(ids)]
    per = sel.groupby("stratum").agg(n=("event", "size"), x=("event", "sum"))
    per = per.join(totals[["N", "K"]])
    return phrases.stratified_exact(per["n"].to_numpy(int), per["x"].to_numpy(int), per["N"].to_numpy(int),
                                    per["K"].to_numpy(int))


def plot_validation(det, nmin, base, path):
    fig, ax = plt.subplots(figsize=(8, 5.4))
    cols = {"null": "#666666", "0.5": "#257de0", "0.75": "#f47230", "1.0": "#00b894"}
    for h, col in cols.items():
        y = [det[h][str(n)] for n in GRID_N]
        lab = f"null plant (share = team base, mean {base:.2f})" if h == "null" else f"share followed by a stop h = {h}"
        ax.plot(GRID_N, y, "-o", color=col, lw=2, ms=8, label=lab)
    ax.axhline(0.80, color="#191919", lw=1, ls="--")
    ax.text(GRID_N[-1], 0.81, "0.80", ha="right", va="bottom", fontsize=8)
    ax.axvline(MIN_MSGS - 0.5, color="#9c9c9c", lw=1, ls=":")
    ax.text(MIN_MSGS - 0.4, 0.5, "candidate floor", rotation=90, va="center", fontsize=8, color="#666666")
    if nmin is not None:
        ax.annotate(f"minimum detectable code: n = {nmin}", (nmin, det["1.0"][str(nmin)]), xytext=(20, -70),
                    textcoords="offset points", fontsize=8, arrowprops={"arrowstyle": "-", "color": "#666666"})
    ax.set_xticks(GRID_N)
    ax.set_xlabel("Planted occurrences n (messages)")
    ax.set_ylabel(f"Detection probability, {REPS} replicates (-)")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False)
    ax.set_title(f"Planted-code power test: exact stratified test, Tarone screen + BH q = {Q}\n"
                 f"synthetic plant on measured radio · {SEASON_TAG} · {SAMPLE_TAG}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    msgs, windows, pit = load()
    m = phrases.discovery_messages(msgs, windows, pit, WINDOW[0], WINDOW[1], TAIL_LAPS)
    m["team_l"] = phrases.team_lineage(m["team"])
    tokens = lexicon.normalised(m["text"]).str.split()
    grams = [phrases.ngrams(t, NMAX) for t in tokens]
    totals = phrases.stratum_totals(m, "team_l")
    ex = phrases.explode_grams(m, grams, "team_l")
    cand = phrases.candidates(ex, MIN_MSGS)
    real = phrases.test_table(ex, cand, totals)
    base = float(m["event"].mean())
    team_base = m.groupby("team_l")["event"].mean()

    rng = np.random.default_rng(SEED)
    teams = sorted(m["team_l"].unique())
    det = {}
    for h in GRID_H:
        hk = "null" if h is None else str(h)
        det[hk] = {}
        for n in GRID_N:
            hits = 0
            done = 0
            while done < REPS:
                team = teams[rng.integers(len(teams))]
                ids = phrases.plant(m, "team_l", team, n, h, rng)
                if not ids:
                    continue
                done += 1
                if n < MIN_MSGS:
                    continue
                p, _, pmin = plant_test(m, ids, totals)
                rej, _, _ = phrases.tarone_bh(np.r_[real["p"], p], np.r_[real["p_min"], pmin], Q)
                hits += bool(rej[-1])
            det[hk][str(n)] = hits / REPS
            print(f"h={hk:<5} n={n:>2}  detection {hits / REPS:.3f}")

    curve = [det["1.0"][str(n)] for n in GRID_N]
    nmin = next((n for n in GRID_N if det["1.0"][str(n)] >= 0.80), None)
    checks = {
        "B0": base,
        "P1": det["1.0"]["12"],
        "P2": max(det[hk]["3"] for hk in det),
        "P3": det["null"]["20"],
    }
    p4 = bool(all(a <= b for a, b in zip(curve[1:], curve[2:])))
    _, _, kept = phrases.tarone_bh(real["p"].to_numpy(), real["p_min"].to_numpy(), Q)
    report = {
        "n_messages": int(len(m)), "n_strata": int(len(totals)), "teams": teams,
        "team_names_raw": sorted(m["team"].dropna().unique().tolist()),
        "event_share_by_team": {k: float(v) for k, v in team_base.items()},
        "n_candidates": int(len(real)), "n_after_screen": kept,
        "detection": det, "minimum_detectable_n": nmin, "checks": checks, "P4_monotone": p4,
    }
    prov = {"transcript_sha256": TRANSCRIPT_SHA256, "messages_lap_sha256": MESSAGES_SHA256, "seed": SEED,
            "reps": REPS, "window": list(WINDOW), "nmax": NMAX, "min_msgs": MIN_MSGS, "q": Q,
            "python_version": platform.python_version(), "pandas_version": pd.__version__,
            "season_tag": SEASON_TAG, "sample_tag": SAMPLE_TAG}
    FIGURES.mkdir(exist_ok=True)
    plot_validation(det, nmin, base, FIG)
    OUT.write_text(json.dumps({"report": report, "provenance": prov}, indent=2))

    print(f"discovery messages {len(m)}, strata {len(totals)}, candidates {len(real)}, after screen {kept}")
    print(f"team names merged: {report['team_names_raw']} -> {teams}")
    labels = {"B0": "event share among discovery messages", "P1": "detection at n = 12, h = 1.0",
              "P2": "detection at n = 3, any h", "P3": "null-plant detection at n = 20"}
    for cid, v in checks.items():
        print(f"{cid} {labels[cid]}: {v:.3f}  {BRACKETS[cid]}  {'PASS' if within(cid, v) else 'FAIL'}")
    print(f"P4 detection rises with n at h = 1.0 (n = 5 to 20): {'PASS' if p4 else 'FAIL'}")
    print(f"minimum detectable code at h = 1.0: n = {nmin}")
    print(f"wrote {OUT.relative_to(ROOT)}, {FIG.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
