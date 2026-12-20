import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rcl import align, audio, batch, coverage, hazard, lexicon, outcomes, phrases

ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data" / "interim"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
CACHE = ROOT / "data" / "cache" / "openf1"
TRANSCRIPTS = INTERIM / "transcripts_medium.parquet"
MESSAGES = INTERIM / "messages_lap.parquet"
CLAIMS = INTERIM / "claims_lexicon.parquet"
EXTRACT = RESULTS / "claims_extract.json"
OUT = RESULTS / "hazard_dev.json"
ROWS_OUT = INTERIM / "hazard_rows.parquet"
FIG_VAL = FIGURES / "hazard_dev_reliability_floor.png"
FIG_ENG = FIGURES / "hazard_dev_traces.png"

TRANSCRIPT_SHA256 = "af2df60aeb719aa8b3de7af5906d3470637c3833e957c81e8f36e5f713f03997"
MESSAGES_SHA256 = "d658b48acc3f468cc16c61cdb76b739d88ae7a51f9aba55fe52d5b2e6f85dbbb"
SEED = 6013
PLACEBO_REPS = 200
FALSE_ALARM = 0.10  # ASSUMED: A55
PHRASE_WINDOW = (-1, 3)  # as phrase discovery
PHRASE_MIN_MSGS = 5  # as phrase discovery
PHRASE_Q = 0.10  # as phrase discovery
NMAX = 4  # as phrase discovery
BLOCKS = ("2023", "2024", "2025", "2026a")
TARGETS = ("2024", "2025", "2026a")
ERAS = {2023: "2023-2024", 2024: "2023-2024", 2025: "2025"}
BRACKETS = {"H1": (0.95, None), "H2": (0.025, 0.045), "H3": (0.95, None), "H4": (0.70, None), "H5": (20.0, 27.0),
            "H6_2023-2024": (0.04, 0.10), "H6_2025": (0.01, 0.04), "D1_rows": (60000, 95000),
            "D1_stops": (2200, 3200), "D2": (1.2, 2.2), "D3": (-0.002, 0.006), "D4": (None, 0.002),
            "D5": (0.03, 0.20), "D6": (0.8, 1.2)}
KIND = {"H1": "prediction", "H2": "prediction", "H3": "prediction", "H4": "prediction", "H5": "computation check",
        "H6_2023-2024": "computation check", "H6_2025": "computation check", "D1_rows": "prediction",
        "D1_stops": "prediction", "D2": "prediction", "D3": "prediction", "D4": "prediction", "D5": "prediction",
        "D6": "prediction", "D7": "computation check"}
SEASON_TAG = "2023-2025 history, R26 rounds 1-12"
SAMPLE_TAG = "broadcast radio sample, aired radio only"


def within(cid, v):
    lo, hi = BRACKETS[cid]
    return v is not None and np.isfinite(v) and (lo is None or v >= lo) and (hi is None or v <= hi)


def fetch(sessions, endpoint):
    frames = []
    for key in sessions["session_key"].astype(int):
        d = coverage.cached_get(CACHE, endpoint, session_key=key)
        if len(d):
            frames.append(d.assign(session_key=key))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def block_of(season, rnd):
    return "2026a" if season == 2026 else str(season)


def load():
    t = pd.read_parquet(TRANSCRIPTS)
    if batch.table_sha256(t, ["source_id", "ok", "text", "n_tokens"]) != TRANSCRIPT_SHA256:
        sys.exit("STOP: transcript hash differs from the reference")
    msgs = pd.read_parquet(MESSAGES)
    if batch.table_sha256(msgs, ["source_id", "lap", "is_call", "is_box"]) != MESSAGES_SHA256:
        sys.exit("STOP: message-lap hash differs from the reference")
    audio.assert_sealed(msgs)
    ext = json.loads(EXTRACT.read_text())["report"]
    c = pd.read_parquet(CLAIMS)
    if batch.table_sha256(c, ["source_id"] + list(lexicon.CATEGORIES)) != ext["claims_sha256"]:
        sys.exit("STOP: claims table hash differs from results/claims_extract.json")
    msgs = msgs.merge(c[["source_id"] + list(lexicon.CATEGORIES)], on="source_id", how="left").merge(
        t[["source_id", "text"]], on="source_id", how="left", validate="one_to_one")
    sessions = align.open_sessions(CACHE)
    circ = []
    for y in sorted(sessions["season"].unique()):
        s = coverage.cached_get(CACHE, "sessions", year=int(y), session_name="Race")
        circ.append(s[["session_key", "circuit_key"]])
    circ = pd.concat(circ, ignore_index=True).drop_duplicates("session_key")
    circ["session_key"] = circ["session_key"].astype("Int64")
    sessions = sessions.merge(circ, on="session_key", how="left")
    msgs = msgs[msgs["session_key"].isin(sessions["session_key"].astype(int))].reset_index(drop=True)
    data = {e: fetch(sessions, e) for e in ("laps", "pit", "stints", "race_control", "weather")}
    return msgs, data, sessions


def prepare(data, sessions, stop_offsets=(0, 1, 2), status_start=False):
    windows = align.lap_windows(data["laps"])
    pit_tab = align.pit_table(data["pit"])
    end = windows.groupby("session_key")["t_end"].max().to_dict()
    periods = outcomes.status_periods(data["race_control"], end)
    status = outcomes.lap_status(windows, periods)
    tab = outcomes.stops(pit_tab, data["stints"], periods, offsets=stop_offsets)
    tab, n_pen = outcomes.penalty_flags(tab, data["race_control"])
    loss = hazard.pit_loss(tab, sessions)
    rows, info = hazard.assemble(windows, status, tab, data["stints"], data["weather"], sessions, loss)
    if status_start:
        st = hazard.status_at_start(rows, periods)
        rows["sc"], rows["vsc"] = st["sc"], st["vsc"]
    rows["block"] = [block_of(s, r) for s, r in zip(rows["season"], rows["round"])]
    rows["race"] = rows["session_key"].astype(str)
    return {"windows": windows, "pit_tab": pit_tab, "periods": periods, "tab": tab, "rows": rows,
            "loss": loss, "info": info | {"penalty_messages": n_pen}}


def phrase_sets(msgs, windows, pit_tab):
    m = msgs.copy()
    m["block"] = [block_of(s, r) for s, r in zip(m["season"], m["round"])]
    sets = {"2023": []}
    for i, b in enumerate(BLOCKS[1:] + ("sealed",), start=1):
        train = m[m["block"].isin(BLOCKS[:i])]
        disc = phrases.discovery_messages(train, windows, pit_tab, PHRASE_WINDOW[0], PHRASE_WINDOW[1],
                                          hazard.TAIL_LAPS)
        grams = [phrases.ngrams(t, NMAX) for t in lexicon.normalised(disc["text"].fillna("")).str.split()]
        sets[b] = hazard.pooled_phrases(disc, grams, PHRASE_MIN_MSGS, PHRASE_Q)
    return sets


def flagged(msgs, sets):
    parts = []
    for b in BLOCKS:
        sel = [block_of(s, r) == b for s, r in zip(msgs["season"], msgs["round"])]
        parts.append(hazard.message_flags(msgs[sel], sets[b]))
    return pd.concat(parts, ignore_index=True)


def radio(rows, msgs_f, P, covered, **kw):
    return hazard.radio_features(rows, msgs_f, P["windows"], hazard.out_laps(P["tab"]), covered, **kw)


def knots_for(d):
    return {"age": hazard.spline_knots(d["tyre_age"]), "progress": hazard.spline_knots(d["progress"])}


def forward(d, models, drop_cols=()):
    """Forward-chained predictions on the target blocks; fits and their info."""
    preds = {m: np.full(len(d), np.nan) for m in models}
    clim = np.full(len(d), np.nan)
    infos = {}
    for i, b in enumerate(TARGETS, start=1):
        tr = d["block"].isin(BLOCKS[:i]).to_numpy()
        te = (d["block"] == b).to_numpy()
        kn = knots_for(d[tr])
        clim[te] = d.loc[tr, "y"].mean()
        for m in models:
            X = hazard.model_columns(d, kn, [c for c in hazard.MODELS[m] if c not in drop_cols])
            X = X.drop(columns=[c for c in drop_cols if c in X.columns])
            beta, _, info = hazard.fit(X[tr], d.loc[tr, "y"])
            if not info["converged"]:
                sys.exit(f"STOP: model {m} did not converge on the fold ending before {b}")
            preds[m][te] = hazard.predict(beta, X[te])
            infos[f"{m}|{b}"] = info
    return preds, clim, infos


def dev_metrics(d, preds, clim):
    ev = d["block"].isin(TARGETS).to_numpy()
    y = d.loc[ev, "y"].to_numpy(float)
    out = {"n_rows": int(ev.sum()), "n_stops": int(y.sum())}
    pb = preds["B"][ev]
    out["bss_B_vs_climatology"] = hazard.brier_skill(pb, clim[ev], y)
    out["calibration_B"] = dict(zip(("intercept", "slope"), hazard.calibration(pb, y)))
    for m, p in preds.items():
        out[f"auc_{m}"] = hazard.auc(p[ev], y)
        out[f"logloss_{m}"] = hazard.log_loss(p[ev], y)
        if m != "B":
            out[f"bss_{m}_vs_B"] = hazard.brier_skill(p[ev], pb, y)
    out["by_block"] = {b: {"bss_R_vs_B": hazard.brier_skill(preds["R"][(d["block"] == b).to_numpy()],
                                                             preds["B"][(d["block"] == b).to_numpy()],
                                                             d.loc[d["block"] == b, "y"]),
                           "rows": int((d["block"] == b).sum()), "stops": int(d.loc[d["block"] == b, "y"].sum())}
                       for b in TARGETS}
    green = ev & ~d["sc"].to_numpy(bool) & ~d["vsc"].to_numpy(bool)
    out["bss_R_vs_B_green"] = hazard.brier_skill(preds["R"][green], preds["B"][green], d.loc[green, "y"])
    cov = ev & (d["no_cov"].to_numpy() == 0)
    out["bss_R_vs_B_with_radio"] = hazard.brier_skill(preds["R"][cov], preds["B"][cov], d.loc[cov, "y"])
    return out


def full_fit(d):
    tr = d["block"].isin(BLOCKS).to_numpy()
    kn = knots_for(d[tr])
    out = {"knots": {k: v.tolist() for k, v in kn.items()}}
    for m in hazard.MODELS:
        X = hazard.model_columns(d, kn, hazard.MODELS[m])
        beta, se, info = hazard.fit(X[tr], d.loc[tr, "y"])
        if not info["converged"]:
            sys.exit(f"STOP: full model {m} did not converge")
        p = hazard.predict(beta, X[tr])
        out[m] = {"beta": beta.to_dict(), "se": se.to_dict(), "info": info,
                  "tau": hazard.alarm_threshold(p, d.loc[tr, "y"], FALSE_ALARM),
                  "odds_ratios": {c: [float(np.exp(beta[c])), float(np.exp(beta[c] - 1.96 * se[c])),
                                      float(np.exp(beta[c] + 1.96 * se[c]))]
                                  for c in hazard.MODELS[m] if np.isfinite(se[c])}}
    return out


def placebo_floor(d, msgs_f, P, covered, preds_b, rng):
    ev = d["block"].isin(TARGETS).to_numpy()
    y = d.loc[ev, "y"].to_numpy(float)
    base = d.drop(columns=hazard.TRAFFIC + hazard.TEXT + ["fleet_rate"])
    vals = []
    t0 = time.time()
    for i in range(PLACEBO_REPS):
        sh = hazard.placebo_shift(msgs_f, P["windows"], rng)
        dp = base.join(radio(base, sh, P, covered))
        pr, _, _ = forward(dp, ("R",))
        vals.append(hazard.brier_skill(pr["R"][ev], preds_b[ev], y))
        if i == 0:
            print(f"  placebo: first replicate {time.time() - t0:.1f} s; about "
                  f"{(time.time() - t0) * PLACEBO_REPS / 60:.0f} min for {PLACEBO_REPS}")
    return np.array(vals)


def checks(d, P, data, sets, dev, fullf, floor):
    w = P["windows"]
    lp = data["laps"].dropna(subset=["lap_number"]).copy()
    lp["session_key"] = lp["session_key"].astype("Int64")
    last = lp.groupby("session_key")["lap_number"].max()
    cand = lp[(lp["lap_number"] >= 2) & (lp["lap_number"] <= lp["session_key"].map(last) - hazard.TAIL_LAPS)]
    tab = P["tab"].copy()
    tab["session_key"] = tab["session_key"].astype("Int64")
    tl = tab["session_key"].map(w.groupby("session_key")["lap_number"].max())
    m4 = tab[tab["is_stop"] & (tab["pit_lap"] >= 2) & (tab["pit_lap"] <= tl - hazard.TAIL_LAPS)]
    sc = P["sessions"][["session_key", "circuit_key"]].copy()
    sc["session_key"] = sc["session_key"].astype("Int64")
    per_circ = tab[tab["is_stop"] & tab["lane_duration"].notna()].merge(sc, on="session_key")
    era = d["season"].map(ERAS)
    out = {"H1": float(cand["date_start"].notna().mean()), "H2": float(d["y"].mean()),
           "H3": float(d["y"].sum() / len(m4)), "H4": float((~d["gap_capped"]).mean()),
           "H5": float(per_circ.groupby("circuit_key")["lane_duration"].median().median()),
           "H6_2023-2024": float(d.loc[era == "2023-2024", "m1"].mean()),
           "H6_2025": float(d.loc[era == "2025", "m1"].mean()),
           "D1_rows": float(len(d)), "D1_stops": float(d["y"].sum()),
           "D2": fullf["R"]["odds_ratios"]["m1"][0], "D3": dev["bss_R_vs_B"],
           "D4": float(np.quantile(floor, 0.95)), "D5": dev["bss_B_vs_climatology"],
           "D6": dev["calibration_B"]["slope"]}
    res = {k: {"value": v, "bracket": BRACKETS[k], "kind": KIND[k], "pass": within(k, v)} for k, v in out.items()}
    res["D7"] = {"value": "box" in sets["2026a"], "bracket": "yes", "kind": KIND["D7"], "pass": "box" in sets["2026a"]}
    return res


def plot_validation(d, preds, floor, bss, path):
    ev = d["block"].isin(TARGETS).to_numpy()
    y = d.loc[ev, "y"].to_numpy(float)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.6))
    top = 0.0
    for m, mk in (("B", "o"), ("R", "s")):
        r = hazard.reliability(preds[m][ev], y)
        top = max(top, float(r["p_mean"].max()), float(r["y_rate"].max()))
        a.plot(r["p_mean"], r["y_rate"], mk + "-", ms=4, label={"B": "baseline", "R": "baseline + radio"}[m])
    top = 1.15 * max(top, 0.01)
    a.plot([0, top], [0, top], "k:", lw=1, label="perfect calibration")
    a.set_xlim(0, top)
    a.set_ylim(0, top)
    a.set_xlabel("predicted stop probability per lap (decile mean)")
    a.set_ylabel("observed stop rate per lap (decile)")
    a.set_title("Reliability, forward-chained development\n2024, 2025, R26 rounds 1-12")
    a.legend(fontsize=8)
    b.hist(floor, bins=30, color="0.7", label=f"placebo radio, {len(floor)} shifts")
    b.axvline(np.quantile(floor, 0.95), color="k", ls="--", label="noise floor (95th percentile)")
    b.axvline(bss, color="C3", lw=2, label=f"observed BSS {bss:.4f}")
    b.set_xlabel("Brier skill score, radio vs baseline (-)")
    b.set_ylabel("replicates")
    b.set_title("Noise floor: message laps shifted within driver-race")
    b.legend(fontsize=8)
    fig.text(0.01, 0.005, f"{SEASON_TAG}; {SAMPLE_TAG}; lexicon v1 claims", fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_engineering(d, preds, msgs_f, P, path):
    ev = (d["block"] == "2026a").to_numpy()
    m = msgs_f.dropna(subset=["lap"]).copy()
    m["session_key"] = m["session_key"].astype("Int64")
    m["driver_number"] = m["driver_number"].astype(int).astype(str)
    m = m[m["season"] == 2026]
    top = m.groupby(["session_key", "driver_number"]).size().sort_values(ascending=False).head(3).index
    fig, axes = plt.subplots(len(top), 1, figsize=(10, 2.6 * max(len(top), 1)), squeeze=False)
    for ax, (sk, dn) in zip(axes[:, 0], top):
        sel = ev & (d["session_key"] == sk).to_numpy() & (d["driver_number"] == dn).to_numpy()
        g = d[sel]
        ax.plot(g["lap_number"], preds["B"][sel], "-", color="0.4", label="baseline")
        ax.plot(g["lap_number"], preds["R"][sel], "-", color="C3", label="baseline + radio")
        for lap in g.loc[g["y"] == 1, "lap_number"]:
            ax.axvline(lap, color="k", lw=1.2)
        mm = m[(m["session_key"] == sk) & (m["driver_number"] == dn)]
        ymax = float(np.nanmax(preds["R"][sel])) if sel.any() else 0.1
        ax.plot(mm["lap"], np.full(len(mm), 1.05 * ymax), "|", color="C0", ms=10, label="aired message")
        pa = mm[mm["pit_any"] > 0]
        ax.plot(pa["lap"], np.full(len(pa), 1.12 * ymax), "v", color="C1", ms=6, label="lexicon pit claim")
        rnd = int(g["round"].iloc[0]) if len(g) else 0
        ax.set_title(f"R26 round {rnd}, car {dn}: stop probability per lap (black lines: in-laps)", fontsize=9)
        ax.set_ylabel("P(stop on lap)")
    axes[-1, 0].set_xlabel("lap")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, fontsize=8, ncol=4, loc="upper center")
    fig.text(0.01, 0.005, f"R26 rounds 1-12 (development, forward-chained); {SAMPLE_TAG}", fontsize=7)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def sensitivity_bss(d_fn):
    d = d_fn()
    pr, _, _ = forward(d, ("B", "R"))
    ev = d["block"].isin(TARGETS).to_numpy()
    return hazard.brier_skill(pr["R"][ev], pr["B"][ev], d.loc[ev, "y"])


def main():
    t_start = time.time()
    msgs, data, sessions = load()
    P = prepare(data, sessions)
    P["sessions"] = sessions
    sets = phrase_sets(msgs, P["windows"], P["pit_tab"])
    msgs_f = flagged(msgs, sets)
    covered = set(msgs["session_key"].dropna().astype(int))
    rows = P["rows"]
    d = rows.join(radio(rows, msgs_f, P, covered))
    print(f"rows {len(d)}, stops {int(d['y'].sum())}, rows without stint {P['info']['rows_without_stint']}, "
          f"pit-loss sources {P['loss']['pit_loss_src'].value_counts().to_dict()}")
    print(f"phrase sets: { {k: v for k, v in sets.items()} }")

    preds, clim, infos = forward(d, tuple(hazard.MODELS))
    dev = dev_metrics(d, preds, clim)
    fullf = full_fit(d)
    print("noise floor (placebo radio):")
    floor = placebo_floor(d, msgs_f, P, covered, preds["B"], np.random.default_rng(SEED))
    chk = checks(d, P, data, sets, dev, fullf, floor)
    for k, v in chk.items():
        val = v["value"]
        s = f"{val:.4f}" if isinstance(val, float) else str(val)
        print(f"  {k}: {s}  {v['bracket']}  {v['kind']}  {'PASS' if v['pass'] else 'FAIL'}")

    base = d.drop(columns=hazard.TRAFFIC + hazard.TEXT + ["fleet_rate"])
    sens = {}
    sens["echo_kept"] = sensitivity_bss(lambda: base.join(radio(base, msgs_f, P, covered, keep_echo=True)))
    for k in (10.0, 40.0):
        sens[f"k_{int(k)}"] = sensitivity_bss(lambda k=k: base.join(radio(base, msgs_f, P, covered, k=k)))
    pr, _, _ = forward(d, ("B", "R"), drop_cols=("m2",))
    ev = d["block"].isin(TARGETS).to_numpy()
    sens["traffic_l1_only"] = hazard.brier_skill(pr["R"][ev], pr["B"][ev], d.loc[ev, "y"])
    pr, _, _ = forward(d, ("B", "R"), drop_cols=("gap_minus_loss", "free_stop"))
    sens["no_pit_loss_feature"] = hazard.brier_skill(pr["R"][ev], pr["B"][ev], d.loc[ev, "y"])
    nopen = d[~d["penalty_stop"]].reset_index(drop=True)
    sens["penalty_stops_dropped"] = sensitivity_bss(lambda: nopen)
    for name, kw in (("status_at_lap_start", {"status_start": True}), ("strict_stop_rule", {"stop_offsets": (1,)})):
        Q = prepare(data, sessions, **kw)
        r2 = Q["rows"]
        sens[name] = sensitivity_bss(lambda r2=r2, Q=Q: r2.join(radio(r2, msgs_f, Q, covered)))
    for cap in (30.0, 90.0):
        g = hazard.gap_behind(P["windows"], cap=cap).rename(columns={"gap_behind": "gb", "gap_capped": "gc"})
        dd = d.merge(g, on=hazard.KEYS + ["lap_number"], how="left")
        dd["gap_minus_loss"] = (dd["gb"].fillna(cap) - dd["pit_loss"]).clip(-hazard.GAP_CLIP_S, hazard.GAP_CLIP_S)
        dd["free_stop"] = dd["gb"].fillna(cap) > dd["pit_loss"]
        sens[f"gap_cap_{int(cap)}"] = sensitivity_bss(lambda dd=dd: dd)
    print(f"development: BSS R vs B {dev['bss_R_vs_B']:.5f}; R_T {dev['bss_R_T_vs_B']:.5f}; "
          f"R_X {dev['bss_R_X_vs_B']:.5f}; noise floor {np.quantile(floor, 0.95):.5f}")
    print(f"sensitivities (BSS R vs B): { {k: round(v, 5) for k, v in sens.items()} }")
    print(f"odds ratios (full fit, R): {fullf['R']['odds_ratios']}")

    FIGURES.mkdir(exist_ok=True)
    plot_validation(d, preds, floor, dev["bss_R_vs_B"], FIG_VAL)
    plot_engineering(d, preds, msgs_f, P, FIG_ENG)
    d.to_parquet(ROWS_OUT, index=False)
    prov = {"transcript_sha256": TRANSCRIPT_SHA256, "messages_lap_sha256": MESSAGES_SHA256,
            "lexicon_sha256": lexicon.spec_sha256(), "rows_sha256": rows_sha256(d), "seed": SEED,
            "placebo_reps": PLACEBO_REPS, "python_version": platform.python_version(),
            "pandas_version": pd.__version__, "season_tag": SEASON_TAG, "sample_tag": SAMPLE_TAG,
            "runtime_min": (time.time() - t_start) / 60}
    report = {"checks": chk, "development": dev, "fold_fits": infos, "full_fit": fullf, "phrase_sets": sets,
              "noise_floor": {"q95": float(np.quantile(floor, 0.95)), "mean": float(floor.mean()),
                              "sd": float(floor.std())},
              "sensitivities": sens, "data_info": P["info"],
              "pit_loss_sources": P["loss"]["pit_loss_src"].value_counts().to_dict()}
    OUT.write_text(json.dumps({"report": report, "provenance": prov}, indent=2, default=float))
    print(f"wrote {OUT.relative_to(ROOT)}, {FIG_VAL.relative_to(ROOT)}, {FIG_ENG.relative_to(ROOT)}")


def rows_sha256(d):
    cols = ["session_key", "driver_number", "lap_number", "y"] + hazard.TRAFFIC + hazard.TEXT
    x = d[cols].sort_values(["session_key", "driver_number", "lap_number"]).reset_index(drop=True)
    return hashlib.sha256(x.to_csv(index=False).encode("utf-8")).hexdigest()


if __name__ == "__main__":
    main()
