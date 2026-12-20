import json
import platform
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from rcl import align, audio, batch, coverage, lexicon, phrases

ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data" / "interim"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
CACHE = ROOT / "data" / "cache" / "openf1"
TRANSCRIPTS = INTERIM / "transcripts_medium.parquet"
MESSAGES = INTERIM / "messages_lap.parquet"
OUT = RESULTS / "phrase_discovery.json"
SIG = RESULTS / "phrase_significant.csv"
FIG = FIGURES / "phrase_discovery_top_and_traffic.png"

TRANSCRIPT_SHA256 = "af2df60aeb719aa8b3de7af5906d3470637c3833e957c81e8f36e5f713f03997"
MESSAGES_SHA256 = "d658b48acc3f468cc16c61cdb76b739d88ae7a51f9aba55fe52d5b2e6f85dbbb"
DISCOVERY = (2023, 2024, 2025)
CHECK = (2026,)
WINDOW = (-1, 3)  # ASSUMED: merged pit-claim window
WINDOW_SENS = ((0, 3), (-1, 1))
TAIL_LAPS = 3  # ASSUMED: final laps excluded, as in the outcome rules
NMAX = 4  # ASSUMED: longest n-gram
MIN_MSGS = 5  # ASSUMED: candidate floor per team, 2023-2025 pooled
MIN_SENS = (3, 8)
Q = 0.10  # ASSUMED: false discovery rate
Q_SENS = (0.05, 0.20)
MIN_DETECTABLE_N = 20  # MEASURED: planted-code power test
PERI = range(-5, 4)
RR_LAPS = (-2, -1)
ERAS = {2023: "2023-2024", 2024: "2023-2024", 2025: "2025"}
BRACKETS = {"D1": (500, 6000), "D2": (5, 200), "T1": (1.3, None)}
SEASON_TAG = "2023-2025 history, R26 rounds 1-12 check"
SAMPLE_TAG = "broadcast radio sample"


def within(cid, v):
    lo, hi = BRACKETS[cid]
    return v is not None and np.isfinite(v) and (lo is None or v >= lo) and (hi is None or v <= hi)


def load(seasons):
    t = pd.read_parquet(TRANSCRIPTS)
    if batch.table_sha256(t, ["source_id", "ok", "text", "n_tokens"]) != TRANSCRIPT_SHA256:
        sys.exit("STOP: transcript hash differs from the reference")
    msgs = pd.read_parquet(MESSAGES)
    if batch.table_sha256(msgs, ["source_id", "lap", "is_call", "is_box"]) != MESSAGES_SHA256:
        sys.exit("STOP: message-lap hash differs from the reference")
    audio.assert_sealed(msgs)
    msgs = msgs[msgs["season"].isin(seasons)]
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
    return msgs, align.lap_windows(pd.concat(laps, ignore_index=True)), align.pit_table(pd.concat(pits, ignore_index=True))


def prepare(msgs, windows, pit, window, team_col="team_l"):
    m = phrases.discovery_messages(msgs, windows, pit, window[0], window[1], TAIL_LAPS)
    m["team_l"] = phrases.team_lineage(m["team"])
    m["team_all"] = "ALL"
    grams = [phrases.ngrams(t, NMAX) for t in lexicon.normalised(m["text"]).str.split()]
    return m, grams


def family(m, grams, team_col, min_msgs):
    totals = phrases.stratum_totals(m, team_col)
    ex = phrases.explode_grams(m, grams, team_col)
    cand = phrases.candidates(ex, min_msgs)
    return phrases.test_table(ex, cand, totals), ex, totals


def judge(tab, q):
    if tab.empty:
        return tab.assign(sig=False, p_adj=1.0), 0
    rej, adj, kept = phrases.tarone_bh(tab["p"].to_numpy(), tab["p_min"].to_numpy(), q)
    return tab.assign(sig=rej, p_adj=adj), kept


def add_intervals(tab):
    ci = [phrases.garwood(int(o)) for o in tab["O"]]
    return tab.assign(lift_lo=[lo / e if e else np.nan for (lo, _), e in zip(ci, tab["E0"])],
                      lift_hi=[hi / e if e else np.nan for (_, hi), e in zip(ci, tab["E0"])])


def check_2026(sig, m26, grams26, team_col):
    if sig.empty or m26.empty:
        return pd.DataFrame(columns=["team", "gram", "n_2026", "O_2026", "E0_2026", "lift_2026"])
    totals = phrases.stratum_totals(m26, team_col)
    ex = phrases.explode_grams(m26, grams26, team_col).merge(sig[["team", "gram"]], on=["team", "gram"])
    if ex.empty:
        return sig[["team", "gram"]].assign(n_2026=0, O_2026=0, E0_2026=0.0, lift_2026=np.nan)
    t = phrases.test_table(ex, sig[["team", "gram"]], totals)
    t = t.rename(columns={"n": "n_2026", "O": "O_2026", "E0": "E0_2026", "lift": "lift_2026"})
    out = sig[["team", "gram"]].merge(t[["team", "gram", "n_2026", "O_2026", "E0_2026", "lift_2026"]],
                                      on=["team", "gram"], how="left")
    return out.fillna({"n_2026": 0, "O_2026": 0, "E0_2026": 0.0})


def driver_laps(windows, msgs_valid):
    w = windows.copy()
    w["driver_number"] = w["driver_number"].astype(str)
    last = w.groupby("session_key")["lap_number"].max()
    w = w[(w["lap_number"] > 1) & (w["lap_number"] <= w["session_key"].map(last) - TAIL_LAPS)]
    w = w[w["session_key"].isin(msgs_valid["session_key"].unique())]
    cnt = msgs_valid.groupby(["session_key", "driver_number", "lap"]).size().rename("msgs")
    dl = w[["session_key", "driver_number", "lap_number"]].rename(columns={"lap_number": "lap"})
    dl["lap"] = dl["lap"].astype(int)
    dl = dl.merge(cnt.reset_index(), on=["session_key", "driver_number", "lap"], how="left").fillna({"msgs": 0})
    return dl


def rate_ratio(cw, ew, cb, eb, conf=0.90):
    """Poisson rate ratio with an exact conditional (binomial) interval."""
    n = cw + cb
    if n == 0 or ew == 0 or eb == 0:
        return np.nan, np.nan, np.nan
    a = (1 - conf) / 2
    lo = stats.beta.ppf(a, cw, cb + 1) if cw > 0 else 0.0
    hi = stats.beta.ppf(1 - a, cw + 1, cb) if cb > 0 else np.inf
    f = eb / ew
    return (cw / ew) / (cb / eb), lo / (1 - lo) * f, (hi / (1 - hi) * f if np.isfinite(hi) and hi < 1 else np.inf)


def traffic(m, windows, pit):
    dl = driver_laps(windows, m)
    dl["era"] = dl["session_key"].map(m.groupby("session_key")["season"].first()).map(ERAS)
    dl["team_l"] = dl.set_index(["session_key", "driver_number"]).index.map(
        m.groupby(["session_key", "driver_number"])["team_l"].first()).to_numpy()
    p = pit[["session_key", "driver_number", "pit_lap"]].dropna()
    p = p[p["session_key"].isin(dl["session_key"].unique())]
    j = dl.reset_index().merge(p, on=["session_key", "driver_number"], how="left")
    rel = j["lap"] - j["pit_lap"]
    j["in_rr"] = rel.isin(RR_LAPS)
    j["in_any"] = rel.between(min(PERI), max(PERI))
    flags = j.groupby("index")[["in_rr", "in_any"]].any()
    dl = dl.join(flags)
    peri = j[j["in_any"]].assign(rel=rel[j["in_any"]].astype(int))
    hist = peri.groupby(["era", "rel"]).agg(msgs=("msgs", "sum"), laps=("msgs", "size"))
    hist["rate"] = hist["msgs"] / hist["laps"]
    base = dl[~dl["in_any"]].groupby("era").agg(msgs=("msgs", "sum"), laps=("msgs", "size"))
    out = {}
    for key, g in [("pooled|" + e, dl[dl["era"] == e]) for e in sorted(dl["era"].dropna().unique())] + \
                  [(f"{t}|{e}", g) for (t, e), g in dl.groupby(["team_l", "era"])]:
        w, b = g[g["in_rr"]], g[~g["in_any"]]
        rr, lo, hi = rate_ratio(float(w["msgs"].sum()), float(len(w)), float(b["msgs"].sum()), float(len(b)))
        out[key] = {"rr": rr, "ci90": [lo, hi], "msgs_window": int(w["msgs"].sum()), "laps_window": int(len(w)),
                    "msgs_base": int(b["msgs"].sum()), "laps_base": int(len(b))}
    return out, hist, base


def plot_engineering(top, hist, base, path):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 7.2), gridspec_kw={"width_ratios": [1.15, 1]})
    if len(top):
        y = np.arange(len(top))[::-1]
        col = np.where(top["sig"], "#257de0", "#9c9c9c")
        a1.hlines(y, top["lift_lo"], top["lift_hi"], color=col, lw=2)
        a1.scatter(top["lift"], y, color=col, s=40, zorder=3)
        a1.set_yticks(y, [f"{t} · \"{g}\" (n={n})" for t, g, n in zip(top["team"], top["gram"], top["n"])], fontsize=7)
        for yy, r in zip(y, top.itertuples()):
            a1.text(r.lift_hi if np.isfinite(r.lift_hi) else r.lift, yy, f"  lead {r.lead:.0f}" if np.isfinite(r.lead) else "",
                    va="center", fontsize=7, color="#666666")
        a1.axvline(1, color="#191919", lw=1, ls="--")
        a1.set_xscale("log")
    a1.set_xlabel("Lift: stops within L-1 ... L+3 against same-driver aired messages (-), 90% interval")
    a1.set_title("Phrases ranked by p (blue: significant, grey: not); lead = median laps to the stop", fontsize=9)
    a1.grid(axis="x", color="#e6e6e6", lw=0.8)
    for era, col in (("2023-2024", "#257de0"), ("2025", "#f47230")):
        if era in hist.index.get_level_values(0):
            h = hist.loc[era].reindex(list(PERI))
            off = -0.2 if era == "2023-2024" else 0.2
            a2.bar(np.array(list(PERI)) + off, h["rate"], 0.38, color=col, label=f"{era} (stop laps)")
            if era in base.index:
                a2.axhline(base.loc[era, "msgs"] / base.loc[era, "laps"], color=col, lw=1.5, ls="--",
                           label=f"{era} baseline (laps away from stops)")
    a2.axvline(0, color="#666666", lw=0.8, ls=":")
    a2.set_xticks(list(PERI))
    a2.set_xlabel("Lap relative to the in-lap (0 = in-lap)")
    a2.set_ylabel("Aired messages per driver-lap (-)")
    a2.set_title("Radio traffic around stops", fontsize=9)
    a2.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    a2.grid(axis="y", color="#e6e6e6", lw=0.8)
    a2.set_axisbelow(True)
    fig.suptitle(f"Outcome-linked phrases and radio traffic around stops · minimum detectable code n = "
                 f"{MIN_DETECTABLE_N}\nmeasured · {SEASON_TAG} · {SAMPLE_TAG} · aired radio only", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    msgs, windows, pit = load(DISCOVERY + CHECK)
    disc = msgs[msgs["season"].isin(DISCOVERY)]
    m, grams = prepare(disc, windows, pit, WINDOW)
    share = m.groupby("stratum")["event"].transform("mean")
    cond_share = float(share[m["event"]].mean())

    team, _, _ = family(m, grams, "team_l", MIN_MSGS)
    team, kept = judge(team, Q)
    team = add_intervals(team)
    pooled, _, _ = family(m, grams, "team_all", MIN_MSGS)
    pooled, kept_p = judge(pooled, Q)
    pooled = add_intervals(pooled)

    m26, g26 = prepare(msgs[msgs["season"].isin(CHECK)], windows, pit, WINDOW)
    sig = team[team["sig"]].sort_values("p")
    chk = check_2026(sig, m26, g26, "team_l")
    sig = sig.merge(chk, on=["team", "gram"], how="left")

    sens = {}
    for mm in MIN_SENS:
        t, _, _ = family(m, grams, "team_l", mm)
        sens[f"min_msgs_{mm}"] = int(judge(t, Q)[0]["sig"].sum())
    for qq in Q_SENS:
        sens[f"q_{qq}"] = int(judge(team.drop(columns=["sig", "p_adj"]), qq)[0]["sig"].sum())
    sens["no_screen"] = int(phrases.bh(team["p"].to_numpy(), Q)[0].sum())
    for w in WINDOW_SENS:
        mw, gw = prepare(disc, windows, pit, w)
        sens[f"window_{w[0]}_{w[1]}"] = int(judge(family(mw, gw, "team_l", MIN_MSGS)[0], Q)[0]["sig"].sum())
    lower = team.copy()
    rej_l, _, kept_l = phrases.tarone_bh(lower["p_lower"].to_numpy(), lower["p_lower_min"].to_numpy(), Q)
    lower_sig = lower[rej_l]

    tr, hist, base = traffic(m, windows, pit)

    pr = pooled.set_index("gram")
    box = pr.loc["box"] if "box" in pr.index else None
    stay = pr.loc["stay out"] if "stay out" in pr.index else None
    d3 = bool(box is not None and box["sig"] and box["lift"] > 1)
    d4 = bool(box is not None and stay is not None and stay["lift"] < box["lift"])
    checks = {"D1": float(len(team)), "D2": float(team["sig"].sum()), "T1": tr.get("pooled|2023-2024", {}).get("rr")}

    cols = ["team", "gram", "n", "O", "E0", "lift", "lift_lo", "lift_hi", "p", "p_adj", "lead", "lead_q25",
            "lead_q75", "n_2026", "O_2026", "E0_2026", "lift_2026"]
    sig[cols].to_csv(SIG, index=False)
    top = pd.concat([team[team["sig"]], team[~team["sig"]]]).sort_values(["sig", "p"], ascending=[False, True]).head(20)
    FIGURES.mkdir(exist_ok=True)
    plot_engineering(top, hist, base, FIG)
    report = {
        "n_messages": int(len(m)), "n_messages_2026": int(len(m26)), "event_share": float(m["event"].mean()),
        "event_share_within_driver_race_of_event_messages": cond_share,
        "team_family": {"m": int(len(team)), "after_screen": kept, "significant": int(team["sig"].sum())},
        "pooled_family": {"m": int(len(pooled)), "after_screen": kept_p, "significant": int(pooled["sig"].sum()),
                          "significant_phrases": pooled[pooled["sig"]].sort_values("p")[
                              ["gram", "n", "O", "E0", "lift", "lift_lo", "lift_hi", "p_adj", "lead"]].to_dict("records")},
        "box": None if box is None else {k: float(box[k]) for k in ("n", "O", "E0", "lift", "p", "p_adj")} | {"sig": bool(box["sig"])},
        "stay_out": None if stay is None else {k: float(stay[k]) for k in ("n", "O", "E0", "lift", "p", "p_adj")} | {"sig": bool(stay["sig"])},
        "lower_tail_exploratory": {"after_screen": kept_l, "significant": lower_sig[["team", "gram", "n", "O", "E0", "lift"]].to_dict("records")},
        "sensitivity_significant_counts": sens, "traffic": tr,
        "checks": checks, "D3": d3, "D4": d4, "minimum_detectable_n": MIN_DETECTABLE_N,
    }
    prov = {"transcript_sha256": TRANSCRIPT_SHA256, "messages_lap_sha256": MESSAGES_SHA256, "window": list(WINDOW),
            "nmax": NMAX, "min_msgs": MIN_MSGS, "q": Q, "python_version": platform.python_version(),
            "pandas_version": pd.__version__, "season_tag": SEASON_TAG, "sample_tag": SAMPLE_TAG}
    OUT.write_text(json.dumps({"report": report, "provenance": prov}, indent=2, default=float))

    print(f"discovery messages {len(m)} (2026 check {len(m26)}), event share {m['event'].mean():.3f}, "
          f"within-driver-race share of event messages {cond_share:.3f}")
    print(f"team family: {len(team)} candidates, {kept} after screen, {int(team['sig'].sum())} significant")
    print(f"pooled family: {len(pooled)} candidates, {kept_p} after screen, {int(pooled['sig'].sum())} significant")
    for cid in ("D1", "D2", "T1"):
        v = checks[cid]
        print(f"{cid}: {v:.3f}  {BRACKETS[cid]}  {'PASS' if within(cid, v) else 'FAIL'}" if v is not None
              else f"{cid}: n/a  FAIL")
    print(f"D3 pooled 'box' significant with lift > 1: {'PASS' if d3 else 'FAIL'}"
          f"  {'' if box is None else f'(lift {box.lift:.2f}, adj p {box.p_adj:.2g})'}")
    print(f"D4 pooled lift 'stay out' < 'box': {'PASS' if d4 else 'FAIL'}"
          f"  {'' if stay is None else f'(stay out lift {stay.lift:.2f})'}")
    print("traffic rate ratio, laps -2 and -1 vs baseline:")
    for k, v in tr.items():
        if k.startswith("pooled"):
            print(f"  {k}: {v['rr']:.2f} [{v['ci90'][0]:.2f}, {v['ci90'][1]:.2f}]")
    print(f"sensitivity (significant counts): {sens}")
    print(f"lower tail (exploratory): {len(lower_sig)} significant")
    print(f"wrote {OUT.relative_to(ROOT)}, {SIG.relative_to(ROOT)}, {FIG.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
