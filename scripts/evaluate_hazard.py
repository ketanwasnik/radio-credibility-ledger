import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import run_hazard_dev as dev
from rcl import align, audio, batch, coverage, hazard, lexicon, transcribe

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "results" / "hazard_frozen.json"
OUT = ROOT / "results" / "hazard_test.json"
ROWS_DEV = ROOT / "data" / "interim" / "hazard_rows.parquet"
ROWS_OUT = ROOT / "data" / "interim" / "hazard_rows_sealed.parquet"
PARTS = ROOT / "data" / "interim" / "transcripts_parts_sealed"
AUDIO_CACHE = ROOT / "data" / "cache" / "audio" / "openf1"
CACHE = dev.CACHE
FIG_VAL = ROOT / "figures" / "hazard_test_reliability.png"
FIG_ENG = ROOT / "figures" / "hazard_test_traces.png"
GUARDED = ["src/rcl", "scripts/evaluate_hazard.py", "scripts/run_hazard_dev.py", "results/hazard_frozen.json"]
YEARS = (2023, 2024, 2025, 2026)
SEALED_YEAR, LAST_OPEN = 2026, 12
WINDOW_PRE = pd.Timedelta(minutes=15)  # as the ingest window
WINDOW_POST = pd.Timedelta(minutes=30)  # as the ingest window
SEED = 6013
BOOT = 2000
BRACKETS = {"T1": (0.0, 0.004), "T2": (0.03, 0.20), "T3": (0.8, 1.2), "T4_rows": (8000, 16000),
            "T4_stops": (250, 600), "T5": (150, 600)}
SEASON_TAG = "R26 rounds 13 onward (sealed), trained on 2023-2025 and R26 rounds 1-12"
SAMPLE_TAG = "broadcast radio sample, aired radio only"


def git(*args):
    r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    return r.returncode, r.stdout.strip()


def guards(freeze):
    """Refuse unless the freeze commit holds the frozen model and code unchanged, the tree is clean and no test result exists."""
    if OUT.exists():
        sys.exit(f"STOP: {OUT.relative_to(ROOT)} exists; the sealed rounds are evaluated once per model version")
    rc, full = git("rev-parse", "--verify", f"{freeze}^{{commit}}")
    if rc:
        sys.exit(f"STOP: {freeze} is not a commit")
    if git("merge-base", "--is-ancestor", full, "HEAD")[0]:
        sys.exit("STOP: the freeze commit is not an ancestor of HEAD")
    if git("diff", "--quiet", full, "HEAD", "--", *GUARDED)[0]:
        sys.exit(f"STOP: {', '.join(GUARDED)} changed since the freeze commit")
    if git("status", "--porcelain", "--untracked-files=no")[1]:
        sys.exit("STOP: tracked files have uncommitted changes")
    rc, _ = git("cat-file", "-e", f"{full}:results/hazard_frozen.json")
    if rc:
        sys.exit("STOP: the freeze commit does not contain results/hazard_frozen.json")
    return full


def sessions_all():
    s = coverage.race_sessions(YEARS, CACHE)
    circ = []
    for y in YEARS:
        c = coverage.cached_get(CACHE, "sessions", year=y, session_name="Race")
        circ.append(c[["session_key", "circuit_key"]])
    circ = pd.concat(circ, ignore_index=True).drop_duplicates("session_key")
    circ["session_key"] = circ["session_key"].astype("Int64")
    return s.merge(circ, on="session_key", how="left")


def is_sealed(s):
    return (s["season"] == SEALED_YEAR) & (s["round"] > LAST_OPEN)


def run_clip(model, sid, mp3, settings):
    row = {"source_id": sid, "ok": False, "error": "", "duration_s": np.nan, "text": "", "n_tokens": 0,
           "n_segments": 0, "t_s": np.nan}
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


def sealed_messages(sealed, frozen):
    """Sealed-round clips in the session window, transcribed with the frozen settings (resumable), as messages."""
    clips, keys = coverage.openf1_race_clips(sealed, CACHE)
    clips = clips.merge(keys[["session_key", "driver_number", "team"]], on=["session_key", "driver_number"],
                        how="left")
    clips = clips.merge(sealed[["session_key", "season", "round", "date_start", "date_end"]], on="session_key")
    clips["in_window"] = ((clips["t_msg_utc"] >= clips["date_start"] - WINDOW_PRE)
                          & (clips["t_msg_utc"] <= clips["date_end"] + WINDOW_POST))
    clips = clips.drop_duplicates("source_id").reset_index(drop=True)
    todo = clips[clips["in_window"]].sort_values("source_id")
    done = batch.done_ids(PARTS)
    settings = {k: v for k, v in frozen["transcriber"].items() if k != "cpu_threads"}
    left = todo[~todo["source_id"].isin(done)]
    print(f"sealed clips: {len(clips)}, in window {len(todo)}, to transcribe {len(left)}")
    if len(left):
        model = transcribe.load_model(frozen["transcriber"]["cpu_threads"], settings)
        t0 = time.perf_counter()
        for k in range(0, len(left), 50):
            chunk = left.iloc[k:k + 50]
            rows = []
            for sid, url in zip(chunk["source_id"], chunk["audio_ref"]):
                try:
                    mp3 = audio.cached_url_bytes(url, AUDIO_CACHE)
                except Exception as e:
                    rows.append({"source_id": sid, "ok": False, "error": "fetch: " + repr(e)[:190],
                                 "duration_s": np.nan, "text": "", "n_tokens": 0, "n_segments": 0, "t_s": np.nan,
                                 "done_utc": datetime.now(timezone.utc).isoformat()})
                    continue
                rows.append(run_clip(model, sid, mp3, settings))
            batch.write_part(rows, PARTS, batch.tag_for(chunk["source_id"]))
            print(f"  {k + len(chunk)} of {len(left)} transcribed ({(time.perf_counter() - t0) / 60:.1f} min)")
    t = batch.read_parts(PARTS)
    m = todo.merge(t[["source_id", "ok", "text"]], on="source_id", how="left")
    n_ok = int(m["ok"].fillna(False).astype(bool).sum())
    m = m[m["ok"].fillna(False).astype(bool)].reset_index(drop=True)
    m["t_msg_utc"] = m["t_msg_utc"].dt.as_unit("us")
    f = lexicon.flags(lexicon.normalised(m["text"]))
    for c in lexicon.CATEGORIES:
        m[c] = f[c].to_numpy()
    return m, {"clips": int(len(clips)), "in_window": int(len(todo)), "transcribed_ok": n_ok}


def frozen_models(frozen):
    knots = {k: np.asarray(v) for k, v in frozen["knots"].items()}
    betas = {m: pd.Series(v["beta"], index=v["columns"]) for m, v in frozen["models"].items()}
    return knots, betas


def predict_all(d, frozen):
    knots, betas = frozen_models(frozen)
    out = {}
    for m, extra in hazard.MODELS.items():
        X = hazard.model_columns(d, knots, extra)
        out[m] = hazard.predict(betas[m], X)
    return out


def evaluate(d, preds, frozen, rng):
    y = d["y"].to_numpy(float)
    race = d["race"].to_numpy()
    point, ci, draws = hazard.race_bootstrap(race, y, preds["R"], preds["B"], BOOT, rng)
    rep = {"n_rows": int(len(d)), "n_stops": int(y.sum()), "n_races": int(d["race"].nunique()),
           "bss_R_vs_B": point["bss"], "bss_R_vs_B_ci95": ci["bss"],
           "logloss_diff_B_minus_R": point["logloss_diff"], "logloss_diff_ci95": ci["logloss_diff"],
           "noise_floor_q95": frozen["noise_floor_q95"]}
    clim = np.full(len(d), frozen["train_event_rate"])
    rep["bss_B_vs_climatology"] = hazard.brier_skill(preds["B"], clim, y)
    rep["calibration_B"] = dict(zip(("intercept", "slope"), hazard.calibration(preds["B"], y)))
    rep["calibration_R"] = dict(zip(("intercept", "slope"), hazard.calibration(preds["R"], y)))
    for m, p in preds.items():
        rep[f"auc_{m}"] = hazard.auc(p, y)
        rep[f"logloss_{m}"] = hazard.log_loss(p, y)
        hit, early = hazard.hit_rates(d, p, frozen["models"][m]["tau"])
        rep[f"hit_rate_{m}"], rep[f"hit_rate_early_{m}"] = hit, early
        if m not in ("B", "R"):
            rep[f"bss_{m}_vs_B"] = hazard.brier_skill(p, preds["B"], y)
    green = ~d["sc"].to_numpy(bool) & ~d["vsc"].to_numpy(bool)
    rep["bss_R_vs_B_green"] = hazard.brier_skill(preds["R"][green], preds["B"][green], y[green])
    cov = d["no_cov"].to_numpy() == 0
    rep["bss_R_vs_B_with_radio"] = (hazard.brier_skill(preds["R"][cov], preds["B"][cov], y[cov])
                                    if cov.any() else np.nan)
    rep["races_without_radio"] = int(d.loc[~cov, "race"].nunique())
    rep["decision"] = {"a_lower_ci_above_0": bool(ci["bss"][0] > 0),
                       "b_above_noise_floor": bool(point["bss"] > frozen["noise_floor_q95"])}
    rep["decision"]["radio_improves"] = rep["decision"]["a_lower_ci_above_0"] and rep["decision"]["b_above_noise_floor"]
    return rep, draws


def within(cid, v):
    lo, hi = BRACKETS[cid]
    return v is not None and np.isfinite(v) and (lo is None or v >= lo) and (hi is None or v <= hi)


def checks(rep, n_ok):
    vals = {"T1": rep["bss_R_vs_B"], "T2": rep["bss_B_vs_climatology"], "T3": rep["calibration_B"]["slope"],
            "T4_rows": float(rep["n_rows"]), "T4_stops": float(rep["n_stops"]), "T5": float(n_ok)}
    out = {k: {"value": v, "bracket": BRACKETS[k], "pass": within(k, v)} for k, v in vals.items()}
    out["T1_decision_not_met"] = {"value": not rep["decision"]["radio_improves"], "bracket": "predicted not met",
                                  "pass": not rep["decision"]["radio_improves"]}
    t6 = rep["bss_R_T_vs_B"] >= rep["bss_R_X_vs_B"]
    out["T6"] = {"value": bool(t6), "bracket": "R_T >= R_X", "pass": bool(t6)}
    return out


def dev_reliability(frozen):
    d = pd.read_parquet(ROWS_DEV)
    preds, _, _ = dev.forward(d, ("B", "R"))
    ev = d["block"].isin(dev.TARGETS).to_numpy()
    return {m: hazard.reliability(preds[m][ev], d.loc[ev, "y"]) for m in ("B", "R")}


def plot_validation(rel_dev, d, preds, draws, rep, path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    top = 0.0
    for ax, title, rel in ((axes[0], "Development (forward-chained)", rel_dev),
                           (axes[1], "Sealed rounds (evaluated once)",
                            {m: hazard.reliability(preds[m], d["y"]) for m in ("B", "R")})):
        for m, mk in (("B", "o"), ("R", "s")):
            r = rel[m]
            top = max(top, float(r["p_mean"].max()), float(r["y_rate"].max()))
            ax.plot(r["p_mean"], r["y_rate"], mk + "-", ms=4, label={"B": "baseline", "R": "baseline + radio"}[m])
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("predicted stop probability per lap (decile mean)")
        ax.set_ylabel("observed stop rate per lap (decile)")
    top = 1.15 * max(top, 0.01)
    for ax in axes[:2]:
        ax.plot([0, top], [0, top], "k:", lw=1, label="perfect calibration")
        ax.set_xlim(0, top)
        ax.set_ylim(0, top)
        ax.legend(fontsize=8)
    b = axes[2]
    b.hist(draws, bins=40, color="0.7", label=f"race bootstrap, {len(draws)} resamples")
    b.axvline(0, color="k", lw=1)
    b.axvline(rep["noise_floor_q95"], color="k", ls="--", label="development noise floor")
    b.axvline(rep["bss_R_vs_B"], color="C3", lw=2, label=f"sealed BSS {rep['bss_R_vs_B']:.4f}")
    lo, hi = rep["bss_R_vs_B_ci95"]
    b.axvspan(lo, hi, color="C3", alpha=0.08, label=f"95% interval [{lo:.4f}, {hi:.4f}]")
    b.set_xlabel("Brier skill score, radio vs baseline (-)")
    b.set_ylabel("resamples")
    b.set_title(f"Headline: {'radio improves' if rep['decision']['radio_improves'] else 'no improvement detected'}",
                fontsize=10)
    b.legend(fontsize=7)
    fig.text(0.01, 0.005, f"{SEASON_TAG}; {SAMPLE_TAG}; lexicon v1 claims", fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_engineering(d, preds, msgs, path):
    m = msgs.dropna(subset=["lap"]).copy()
    m["driver_number"] = m["driver_number"].astype(int).astype(str)
    m["session_key"] = m["session_key"].astype("Int64")
    top = m.groupby(["session_key", "driver_number"]).size().sort_values(ascending=False).head(3).index
    fig, axes = plt.subplots(max(len(top), 1), 1, figsize=(10, 2.6 * max(len(top), 1)), squeeze=False)
    for ax, (sk, dn) in zip(axes[:, 0], top):
        sel = ((d["session_key"] == sk) & (d["driver_number"] == dn)).to_numpy()
        g = d[sel]
        ax.plot(g["lap_number"], preds["B"][sel], "-", color="0.4", label="baseline")
        ax.plot(g["lap_number"], preds["R"][sel], "-", color="C3", label="baseline + radio")
        for lap in g.loc[g["y"] == 1, "lap_number"]:
            ax.axvline(lap, color="k", lw=1.2)
        mm = m[(m["session_key"] == sk) & (m["driver_number"] == dn)]
        ymax = float(np.nanmax(preds["R"][sel])) if sel.any() else 0.1
        ax.plot(mm["lap"], np.full(len(mm), 1.05 * ymax), "|", color="C0", ms=10, label="aired message")
        pa = mm[mm["PIT_NOW"].fillna(False).astype(bool) | mm["PIT_FUTURE"].fillna(False).astype(bool)]
        ax.plot(pa["lap"], np.full(len(pa), 1.12 * ymax), "v", color="C1", ms=6, label="lexicon pit claim")
        rnd = int(g["round"].iloc[0]) if len(g) else 0
        ax.set_title(f"R26 round {rnd}, car {dn}: stop probability per lap (black lines: in-laps)", fontsize=9)
        ax.set_ylabel("P(stop on lap)")
    axes[-1, 0].set_xlabel("lap")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, fontsize=8, ncol=4, loc="upper center")
    fig.text(0.01, 0.005, f"{SEASON_TAG}; {SAMPLE_TAG}", fontsize=7)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def build(frozen):
    """Sealed-round rows with baseline and radio features (pit loss from all earlier races)."""
    sessions = sessions_all()
    sealed = sessions[is_sealed(sessions)].reset_index(drop=True)
    if sealed.empty:
        sys.exit("STOP: no sealed race sessions found")
    data = {e: dev.fetch(sessions, e) for e in ("laps", "pit", "stints", "race_control", "weather")}
    P = dev.prepare(data, sessions)
    msgs, counts = sealed_messages(sealed, frozen)
    windows = P["windows"]
    msgs = align.assign_laps(msgs, windows)
    msgs["driver_number"] = msgs["driver_number"].astype(str)
    msgs = hazard.message_flags(msgs, frozen["phrase_set"])
    rows = P["rows"]
    rows = rows[rows["session_key"].isin(sealed["session_key"])].reset_index(drop=True)
    covered = set(msgs["session_key"].dropna().astype(int))
    d = rows.join(hazard.radio_features(rows, msgs, windows, hazard.out_laps(P["tab"]), covered))
    counts["lapped_messages"] = int(msgs["lap"].notna().sum())
    counts["sealed_rounds"] = sorted(int(r) for r in sealed["round"])
    return d, msgs, counts, P["info"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", required=True, help="freeze commit hash")
    ap.add_argument("--check-only", action="store_true", help="run the guards and stop before any sealed data")
    args = ap.parse_args()
    full = guards(args.freeze)
    print(f"guards passed; freeze commit {full}")
    if args.check_only:
        return
    frozen = json.loads(FROZEN.read_text())
    d, msgs, counts, info = build(frozen)
    preds = predict_all(d, frozen)
    rep, draws = evaluate(d, preds, frozen, np.random.default_rng(SEED))
    chk = checks(rep, counts["transcribed_ok"])
    ROWS_OUT.parent.mkdir(parents=True, exist_ok=True)
    d.to_parquet(ROWS_OUT, index=False)
    plot_validation(dev_reliability(frozen), d, preds, draws, rep, FIG_VAL)
    plot_engineering(d, preds, msgs, FIG_ENG)
    prov = {"freeze_commit": full, "hazard_frozen_sha256": hashlib.sha256(FROZEN.read_bytes()).hexdigest(),
            "seed": SEED, "bootstrap_reps": BOOT, "evaluated_utc": datetime.now(timezone.utc).isoformat(),
            "python_version": platform.python_version(), "pandas_version": pd.__version__,
            "season_tag": SEASON_TAG, "sample_tag": SAMPLE_TAG,
            "reported_with": {"G1": 0.304, "medium_keyword_recall": 0.90, "pit_any_precision_q": 0.839,
                              "pit_any_recall": 0.459, "claims_2026_rounds_1_12": 1}}
    OUT.write_text(json.dumps({"checks": chk, "report": rep, "counts": counts, "data_info": info,
                               "provenance": prov}, indent=2, default=float))
    print(f"sealed rounds {counts['sealed_rounds']}; clips {counts}")
    for k, v in chk.items():
        print(f"  {k}: {v['value']}  {v['bracket']}  {'PASS' if v['pass'] else 'FAIL'}")
    print(f"headline BSS R vs B {rep['bss_R_vs_B']:.5f}  95% {rep['bss_R_vs_B_ci95']}  floor {rep['noise_floor_q95']:.5f}"
          f"  -> {'radio improves' if rep['decision']['radio_improves'] else 'no improvement detected'}")
    print(f"R_T {rep['bss_R_T_vs_B']:.5f}  R_X {rep['bss_R_X_vs_B']:.5f}  green {rep['bss_R_vs_B_green']:.5f}  "
          f"with radio {rep['bss_R_vs_B_with_radio']:.5f}")
    print(f"wrote {OUT.relative_to(ROOT)}, {FIG_VAL.relative_to(ROOT)}, {FIG_ENG.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
