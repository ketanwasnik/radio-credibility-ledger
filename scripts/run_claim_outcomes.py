import json
import platform
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rcl import align, audio, batch, coverage, lexicon, outcomes, phrases

ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data" / "interim"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
CACHE = ROOT / "data" / "cache" / "openf1"
TRANSCRIPTS = INTERIM / "transcripts_medium.parquet"
MESSAGES = INTERIM / "messages_lap.parquet"
CLAIMS = INTERIM / "claims_lexicon.parquet"
SAMPLE = INTERIM / "claims_sample.parquet"
EXTRACT = RESULTS / "claims_extract.json"
OUT = RESULTS / "claim_outcomes.json"
LABELS_OUT = INTERIM / "claim_outcomes.parquet"
FIG_VAL = FIGURES / "claim_outcomes_status_laptime.png"
FIG_ENG = FIGURES / "claim_outcomes_offsets_exclusions.png"

TRANSCRIPT_SHA256 = "af2df60aeb719aa8b3de7af5906d3470637c3833e957c81e8f36e5f713f03997"
MESSAGES_SHA256 = "d658b48acc3f468cc16c61cdb76b739d88ae7a51f9aba55fe52d5b2e6f85dbbb"
CATS = lexicon.CATEGORIES
WINDOWS = {"PIT_ANY": (-1, 3), "PIT_NOW": (-1, 1), "PIT_FUTURE": (0, 3), "STAY_OUT": (0, 2)}  # ASSUMED, see A1, A40
SENS = {"PIT_ANY": [(0, 3), (-1, 1)], "PIT_NOW": [(0, 1), (-1, 2)], "PIT_FUTURE": [(0, 2), (0, 5)],
        "STAY_OUT": [(0, 1), (0, 3)]}
MODE = {"PIT_ANY": "pit", "PIT_NOW": "pit", "PIT_FUTURE": "pit", "STAY_OUT": "stay"}
FALSE_HITS = ["L053", "L065", "L073", "L079", "L103", "L126", "L140", "L253", "L269"]
MISSED = ["L001", "L064", "L124", "L170", "L176", "L221", "L275", "L276", "S003", "S044"]
RED_LANE_S = 600.0  # ASSUMED: a pit-lane record this long spans a suspension
BRACKETS = {"R1": (1.30, None), "R2": (1.20, None), "R3": (0.80, None), "R4": (0.90, None), "R5": (1.0, 1.0),
            "R6": (0, 0), "E1": (20, 55), "E2": (0.60, 0.95), "E3": (20, 55), "E4": (0.40, 0.90), "E5": (4, None),
            "E6": (0.05, 0.35), "E7": (None, 0.10)}
GATE = ("R1",)  # amendment: R2 and R3 reported, not gating
FIRST_RUN = {"R1": 1.301, "R2": 1.076, "R3": 0.571, "R4": 0.860, "R5": 1.000, "R6": 11.0}
LENGTH_GRAMS = ("i", "going", "box", "box this lap")
SEASON_TAG = "2023-2025 history, R26 rounds 1-12"
SAMPLE_TAG = "broadcast radio sample"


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
    if batch.table_sha256(c, ["source_id"] + list(CATS)) != ext["claims_sha256"]:
        sys.exit("STOP: claims table hash differs from results/claims_extract.json")
    msgs = msgs.merge(c[["source_id"] + list(CATS)], on="source_id", how="left").merge(
        t[["source_id", "text"]], on="source_id", how="left")
    sessions = align.open_sessions(CACHE)
    sessions = sessions[sessions["session_key"].isin(msgs["session_key"].dropna().astype(int))]
    data = {e: fetch(sessions, e) for e in ("laps", "pit", "stints", "race_control", "weather")}
    sample = pd.read_parquet(SAMPLE, columns=["lid", "source_id"])
    return msgs, data, sample


def claim_rows(msgs):
    m = msgs
    flags = {"PIT_ANY": m["PIT_NOW"].fillna(False) | m["PIT_FUTURE"].fillna(False),
             "PIT_NOW": m["PIT_NOW"].fillna(False), "PIT_FUTURE": m["PIT_FUTURE"].fillna(False),
             "STAY_OUT": m["STAY_OUT"].fillna(False)}
    cols = ["source_id", "session_key", "driver_number", "team", "season", "round", "lap"]
    return {k: m.loc[v.astype(bool), cols].reset_index(drop=True) for k, v in flags.items()}


def checks_data(status, tab, periods, weather, pit_tab):
    st = status.copy()
    st["dur"] = (st["t_end"] - st["t_start"]).dt.total_seconds()
    pl = tab[["session_key", "driver_number", "pit_lap"]]
    inout = pd.concat([pl.rename(columns={"pit_lap": "lap_number"}),
                       pl.assign(lap_number=pl["pit_lap"] + 1)[["session_key", "driver_number", "lap_number"]]])
    st = st.merge(inout.drop_duplicates().assign(inout=True), on=["session_key", "driver_number", "lap_number"],
                  how="left")
    st["inout"] = st["inout"].fillna(False).astype(bool)
    clean = st[(st["lap_number"] > 1) & ~st["inout"]]
    green = clean[~(clean["sc"] | clean["vsc"] | clean["red"])]
    med = green.groupby("session_key")["dur"].median()
    clean = clean.assign(ratio=clean["dur"] / clean["session_key"].map(med))
    sc = clean[clean["sc"] & ~clean["red"]]["ratio"]
    vsc = clean[clean["vsc"] & ~clean["sc"] & ~clean["red"]]["ratio"]
    redl = clean[clean["red"]]["ratio"]
    red = periods[periods["kind"] == "RED"]
    hits = []
    for _, r in red.iterrows():
        p = pit_tab[(pit_tab["session_key"] == r["session_key"]) & (pit_tab["lane_duration"] >= RED_LANE_S)]
        p = p[(p["t_entry"] < r["t1"]) & (p["t_pit"] > r["t0"])]
        n_drv = status[status["session_key"] == r["session_key"]]["driver_number"].nunique()
        hits.append(p["driver_number"].nunique() / n_drv >= 0.5 if n_drv else False)
    no_red = tab[~tab["under_red"]]
    vals = pd.to_numeric(weather["rainfall"], errors="coerce").dropna().unique() if len(weather) else []
    r6 = int((~periods.loc[periods["kind"].isin(["SC", "VSC"]), "closed"]).sum())
    out = {"R1": float(sc.median()) if len(sc) else np.nan, "R2": float(vsc.median()) if len(vsc) else np.nan,
           "R3": float(np.mean(hits)) if hits else np.nan, "R4": float(no_red["new_stint"].mean()),
           "R5": float(np.isin(vals, [0, 1]).mean()) if len(vals) else np.nan, "R6": float(r6)}
    no_stint = tab[~tab["new_stint"]].merge(
        periods[periods["kind"] == "SC"][["session_key", "t0", "t1"]], on="session_key", how="left")
    no_stint["under_sc"] = (no_stint["t_pit"] > no_stint["t0"]) & (no_stint["t_pit"] < no_stint["t1"])
    kinds = no_stint.groupby(["session_key", "driver_number", "pit_lap"]).agg(
        red=("under_red", "max"), sc=("under_sc", "max"))
    detail = {"n_pit_records": int(len(tab)), "n_under_red": int(tab["under_red"].sum()),
              "no_new_stint": {"total": int(len(kinds)), "under_red": int(kinds["red"].sum()),
                               "under_sc": int((kinds["sc"] & ~kinds["red"]).sum()),
                               "other": int((~kinds["sc"] & ~kinds["red"]).sum())},
              "n_laps_sc": int(len(sc)), "n_laps_vsc": int(len(vsc)), "n_red_periods": int(len(red)),
              "n_sc": int((periods["kind"] == "SC").sum()), "n_vsc": int((periods["kind"] == "VSC").sum()),
              "n_pit_closed": int((periods["kind"] == "PIT_CLOSED").sum())}
    return out, detail, {"green": green["dur"] / green["session_key"].map(med), "SC": sc, "VSC": vsc,
                         "red flag to restart": redl}


def summarise(lab):
    det = lab[lab["label"] != "excluded"]
    n_c = int((det["label"] == "corroborated").sum())
    return {"n": int(len(lab)), "determined": int(len(det)), "corroborated": n_c,
            "contradicted": int(len(det) - n_c), "share": n_c / len(det) if len(det) else np.nan,
            "excluded_by": {k: int(v) for k, v in lab["reason"].value_counts().items()},
            "by_season": {str(s): {"determined": int(len(g)), "corroborated": int((g["label"] == "corroborated").sum())}
                          for s, g in det.groupby("season")}}


def length_diagnostic(msgs, windows, pit_tab):
    disc = msgs[msgs["season"] <= 2025]
    m = phrases.discovery_messages(disc, windows, pit_tab, -1, 3, 3)
    m["team_all"] = "ALL"
    tok = lexicon.normalised(m["text"]).str.split()
    m["n_words"] = tok.map(len)
    ev, ne = m.loc[m["event"], "n_words"], m.loc[~m["event"], "n_words"]
    grams = [phrases.ngrams(t, 4) for t in tok]
    out = {"median_words_event": float(ev.median()), "median_words_other": float(ne.median()),
           "mean_ratio": float(ev.mean() / ne.mean())}
    m["tercile"] = pd.qcut(m["n_words"].rank(method="first"), 3, labels=["short", "mid", "long"]).astype(str)
    for name, key in (("driver_race", "stratum"), ("driver_race_x_length", "stratum_len")):
        mm = m.assign(stratum_len=m["stratum"] + "|" + m["tercile"])
        mm["stratum"] = mm[key]
        ex = phrases.explode_grams(mm, grams, "team_all")
        ex = ex[ex["gram"].isin(LENGTH_GRAMS)]
        cand = ex[["team", "gram"]].drop_duplicates()
        t = phrases.test_table(ex, cand, phrases.stratum_totals(mm, "team_all"))
        out[name] = {r["gram"]: {"n": int(r["n"]), "lift": float(r["lift"]), "p": float(r["p"])}
                     for _, r in t.iterrows()}
    return out


def plot_validation(ratios, path):
    fig, ax = plt.subplots(figsize=(8, 5))
    names = list(ratios)
    data = [np.asarray(ratios[k].dropna(), float) for k in names]
    bp = ax.boxplot(data, showfliers=False, patch_artist=True, widths=0.5)
    for patch in bp["boxes"]:
        patch.set_facecolor("#cce3fd")
        patch.set_edgecolor("#1757ac")
    for med in bp["medians"]:
        med.set_color("#1757ac")
        med.set_linewidth(2)
    ax.set_xticks(range(1, len(names) + 1), [f"{k}\n(n={len(d)} laps)" for k, d in zip(names, data)], fontsize=9)
    ax.axhline(BRACKETS["R1"][0], color="#191919", lw=1, ls="--")
    ax.text(len(names) + 0.45, BRACKETS["R1"][0], "R1 1.30", va="bottom", ha="right", fontsize=8)
    ax.axhline(BRACKETS["R2"][0], color="#666666", lw=1, ls=":")
    ax.text(len(names) + 0.45, BRACKETS["R2"][0], "R2 1.20", va="top", ha="right", fontsize=8, color="#666666")
    ax.set_ylabel("Lap time / race median green lap (-)")
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    ax.set_title("Race status found from race-control text, checked against lap times\n"
                 f"measured · {SEASON_TAG} · in-laps, out-laps and lap 1 removed", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_engineering(labels, path):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.3, 1]})
    cols = {"PIT_ANY": "#257de0", "STAY_OUT": "#f47230"}
    bins = np.arange(-8.5, 9.5, 1)
    for k, col in cols.items():
        d = labels[k]
        d = d[d["label"] != "excluded"]["nearest_offset"].clip(-8, 8).dropna()
        a1.hist(d, bins=bins, alpha=0.55, color=col, label=f"{k} (n={len(d)}; nearest stop, clipped at ±8)")
    lo, hi = WINDOWS["PIT_ANY"]
    a1.axvspan(lo - 0.5, hi + 0.5, color="#257de0", alpha=0.08, label=f"PIT_ANY window L{lo:+d} … L{hi:+d}")
    a1.set_xlabel("In-lap of nearest stop minus claim lap (laps)")
    a1.set_ylabel("Determined claims")
    a1.legend(fontsize=8, frameon=False)
    a1.grid(axis="y", color="#e6e6e6", lw=0.8)
    a1.set_axisbelow(True)
    reasons = list(outcomes.EXCLUSION_ORDER)
    y = np.arange(len(reasons))
    for off, (k, col) in zip((-0.2, 0.2), cols.items()):
        cnt = labels[k]["reason"].value_counts().reindex(reasons).fillna(0)
        a2.barh(y + off, cnt.to_numpy(), 0.38, color=col, label=k)
    a2.set_yticks(y, reasons, fontsize=8)
    a2.invert_yaxis()
    a2.set_xlabel("Claims excluded (first reason)")
    a2.legend(fontsize=8, frameon=False, loc="lower right")
    a2.grid(axis="x", color="#e6e6e6", lw=0.8)
    a2.set_axisbelow(True)
    fig.suptitle(f"Claim outcomes: offset to the nearest stop and exclusions · lexicon {lexicon.VERSION}\n"
                 f"measured · {SEASON_TAG} · {SAMPLE_TAG} · aired radio only", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    msgs, data, sample = load()
    windows = align.lap_windows(data["laps"])
    pit_tab = align.pit_table(data["pit"])
    end = windows.groupby("session_key")["t_end"].max().to_dict()
    periods = outcomes.status_periods(data["race_control"], end)
    status = outcomes.lap_status(windows, periods)
    tab = outcomes.stops(pit_tab, data["stints"], periods)
    tab, n_pen = outcomes.penalty_flags(tab, data["race_control"])
    rain = outcomes.rain_changes(data["weather"]) if len(data["weather"]) else \
        pd.DataFrame(columns=["session_key", "t", "n_change"])
    last = windows.groupby("session_key")["lap_number"].max().to_dict()

    rchk, detail, ratios = checks_data(status, tab, periods, data["weather"], pit_tab)
    tab_strict = outcomes.stops(pit_tab, data["stints"], periods, offsets=(1,))
    tab_strict["penalty_stop"] = tab["penalty_stop"].to_numpy()
    r4_strict = float(tab_strict.loc[~tab_strict["under_red"], "new_stint"].mean())
    offs = outcomes.stint_offsets(pit_tab, data["stints"])
    unm = outcomes.unmatched(data["race_control"])
    pitm = outcomes.pit_messages(data["race_control"])
    ends = periods.groupby(["kind", "end_by"]).size()
    print("data meaning checks (first run as registered -> corrected periods and stint matching):")
    for cid in ("R1", "R2", "R3", "R4", "R5", "R6"):
        v = rchk[cid]
        ok = within(cid, v) if np.isfinite(v) else None
        print(f"  {cid}: first run {FIRST_RUN[cid]:.3f} -> {v:.3f}  {BRACKETS[cid]}  "
              f"{'PASS' if ok else ('not testable' if ok is None else 'FAIL')}{'  (gate)' if cid in GATE else ''}")
    print(f"  R4 under the strict rule (+1 only): {r4_strict:.3f}")
    print(f"  stint start minus in-lap (nearest, >= -1; NaN = none): {offs.to_dict()}")
    print(f"  periods by end: {ends.to_dict()}")
    print(f"  detail: {detail}")
    print(f"  penalty messages matched: {n_pen}; unmatched SafetyCar/Flag messages: {int(unm.sum())} "
          f"({len(unm)} distinct): {unm.head(10).to_dict()}")
    print(f"  messages mentioning the pit: {pitm.head(15).to_dict()}")
    FIGURES.mkdir(exist_ok=True)
    plot_validation(ratios, FIG_VAL)
    gate_fail = [c for c in GATE if np.isfinite(rchk[c]) and not within(c, rchk[c])]
    prov = {"transcript_sha256": TRANSCRIPT_SHA256, "messages_lap_sha256": MESSAGES_SHA256, "windows": WINDOWS,
            "python_version": platform.python_version(), "pandas_version": pd.__version__,
            "season_tag": SEASON_TAG, "sample_tag": SAMPLE_TAG}
    base = {"data_checks": rchk, "data_checks_first_run": FIRST_RUN, "r4_strict": r4_strict,
            "stint_offsets": {str(k): int(v) for k, v in offs.items()},
            "periods_by_end": {f"{k}|{e}": int(v) for (k, e), v in ends.items()},
            "data_detail": detail, "penalty_messages": n_pen,
            "unmatched_messages": {str(k): int(v) for k, v in unm.head(40).items()},
            "pit_messages": {str(k): int(v) for k, v in pitm.head(40).items()}}
    if gate_fail:
        OUT.write_text(json.dumps({"report": base | {"stopped": gate_fail}, "provenance": prov}, indent=2,
                                  default=float))
        sys.exit(f"STOP: status checks {gate_fail} failed; no labels produced (amendment needed)")

    rows = claim_rows(msgs)
    labels, report, sens = {}, {}, {}
    for k, cl in rows.items():
        labels[k] = outcomes.label(cl, WINDOWS[k], status, tab, last, rain, mode=MODE[k])
        report[k] = summarise(labels[k])
        s = {f"window_{a}_{b}": summarise(outcomes.label(cl, (a, b), status, tab, last, rain, mode=MODE[k]))["share"]
             for a, b in SENS[k]}
        s["keep_sc_vsc"] = summarise(outcomes.label(cl, WINDOWS[k], status, tab, last, rain, mode=MODE[k],
                                                    keep_sc=True))["share"]
        s["drop_penalty_stops"] = summarise(outcomes.label(cl, WINDOWS[k], status, tab, last, rain, mode=MODE[k],
                                                           drop_penalty=True))["share"]
        s["strict_stint_rule"] = summarise(outcomes.label(cl, WINDOWS[k], status, tab_strict, last, rain,
                                                          mode=MODE[k]))["share"]
        s["whole_lap_status"] = summarise(outcomes.label(cl, WINDOWS[k], outcomes.lap_status(windows, periods, True),
                                                         tab, last, rain, mode=MODE[k]))["share"]
        sens[k] = s

    cols = ["source_id", "session_key", "driver_number", "team", "season", "round", "lap"]
    lid = sample.set_index("lid")["source_id"]
    sets = {}
    for name, ids in (("false_hits", FALSE_HITS), ("missed", MISSED)):
        sel = msgs[msgs["source_id"].isin(lid.reindex(ids).dropna())][cols].reset_index(drop=True)
        lab = outcomes.label(sel, WINDOWS["PIT_ANY"], status, tab, last, rain, mode="pit")
        sets[name] = summarise(lab) | {"n_found": int(len(sel)), "n_listed": len(ids)}

    pa, so = report["PIT_ANY"], report["STAY_OUT"]
    allc = pd.concat([labels["PIT_ANY"], labels["STAY_OUT"]])
    e = {"E1": float(pa["determined"]), "E2": pa["share"], "E3": float(so["determined"]), "E4": so["share"],
         "E5": float(sets["false_hits"]["determined"]),
         "E6": float((allc["reason"] == "sc_vsc").mean()), "E7": float((allc["reason"] == "retired").mean())}
    length = length_diagnostic(msgs, windows, pit_tab)

    out = pd.concat([v.assign(category=k) for k, v in labels.items()], ignore_index=True)
    tab_flags = tab[["session_key", "driver_number", "pit_lap", "penalty_stop"]]
    out.to_parquet(LABELS_OUT, index=False)
    plot_engineering(labels, FIG_ENG)
    OUT.write_text(json.dumps({"report": base | {"categories": report, "sensitivity_share": sens,
                                                  "q1_sets": sets, "checks": e, "length_diagnostic": length,
                                                  "n_penalty_stops": int(tab_flags["penalty_stop"].sum())},
                               "provenance": prov}, indent=2, default=float))

    for k, r in report.items():
        print(f"{k:<10} n {r['n']:>3}  determined {r['determined']:>3}  corroborated {r['corroborated']:>3}  "
              f"share {r['share']:.3f}  excluded {r['excluded_by']}")
    for k, s in sens.items():
        print(f"  {k} sensitivity shares: " + ", ".join(f"{a} {b:.3f}" for a, b in s.items() if b == b))
    for name, s in sets.items():
        print(f"{name}: found {s['n_found']}/{s['n_listed']}, determined {s['determined']}, "
              f"corroborated {s['corroborated']}")
    labels_e = {"E1": "PIT_ANY determined", "E2": "PIT_ANY corroboration share", "E3": "STAY_OUT determined",
                "E4": "STAY_OUT corroboration share", "E5": "false hits determined",
                "E6": "share excluded by SC/VSC", "E7": "share excluded by retirement"}
    for cid, v in e.items():
        print(f"{cid} {labels_e[cid]}: {v:.3f}  {BRACKETS[cid]}  {'PASS' if within(cid, v) else 'FAIL'}")
    print(f"length: median words {length['median_words_event']:.0f} near stops vs {length['median_words_other']:.0f}, "
          f"mean ratio {length['mean_ratio']:.2f}")
    for g in LENGTH_GRAMS:
        a = length["driver_race"].get(g, {})
        b = length["driver_race_x_length"].get(g, {})
        if a:
            print(f"  '{g}': lift {a['lift']:.2f} (p {a['p']:.2g}) -> length-stratified {b.get('lift', np.nan):.2f} "
                  f"(p {b.get('p', np.nan):.2g})")
    print(f"wrote {OUT.relative_to(ROOT)}, {FIG_VAL.relative_to(ROOT)}, {FIG_ENG.relative_to(ROOT)}, "
          f"{LABELS_OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
