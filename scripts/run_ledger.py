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

from rcl import batch, ledger, phrases

ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data" / "interim"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
LABELS = INTERIM / "claim_outcomes.parquet"
OUTCOMES = RESULTS / "claim_outcomes.json"
PIT_ANY_SCORE = RESULTS / "claims_score_pit_any.json"
OUT = RESULTS / "credibility_ledger.json"
TEAMS_CSV = RESULTS / "credibility_ledger_teams.csv"
FIG_VAL = FIGURES / "ledger_correction_recovery.png"
FIG_ENG = FIGURES / "ledger_forest.png"

SEED = 5531
DRAWS = 10000
REPS_PERM = 10000
REPS_SIM = 2000
DRAWS_SIM = 2000
THETA_GRID = (0.4, 0.6, 0.8)
A0 = (0.0, 0.25, 0.5, 1.0)
CATS = ("PIT_ANY", "PIT_NOW", "PIT_FUTURE", "STAY_OUT")
TEAM_CATS = ("PIT_ANY", "STAY_OUT")
ERAS = {2023: "2023-2024", 2024: "2023-2024", 2025: "2025-2026", 2026: "2025-2026"}
BRACKETS = {"C1": (0.60, 0.70), "C2": (None, 0.05), "C4": (0.10, None), "C5": (None, 0.50), "C6": (0.85, 0.95)}
SEASON_TAG = "2023-2025 history, R26 rounds 1-12"
SAMPLE_TAG = "broadcast radio sample · aired radio only · lexicon v1 claims"


def within(cid, v):
    lo, hi = BRACKETS[cid]
    return v is not None and np.isfinite(v) and (lo is None or v >= lo) and (hi is None or v <= hi)


def counts(d):
    det = d[d["label"] != "excluded"]
    return int((det["label"] == "corroborated").sum()), int(len(det))


def team_cells(d, cat, q, yb, nb, rng):
    det = d[(d["category"] == cat) & (d["label"] != "excluded")]
    g = det.groupby("team_l")["label"].agg(y=lambda s: int((s == "corroborated").sum()), n="size").reset_index()
    fit = ledger.eb_beta_binomial(g["y"].to_numpy(), g["n"].to_numpy())
    a, b = fit["alpha"], fit["beta"]
    if fit["boundary"]:
        a, b = 0.5 + g["y"].sum(), 0.5 + g["n"].sum() - g["y"].sum()
    rows = []
    for _, r in g.iterrows():
        ta, tb = (a, b) if fit["boundary"] else (a + r["y"], b + r["n"] - r["y"])
        med = float(stats.beta.median(ta, tb))
        ci = [float(v) for v in stats.beta.ppf([0.05, 0.95], ta, tb)]
        row = {"category": cat, "team": r["team_l"], "y": int(r["y"]), "n": int(r["n"]), "median": med, "ci90": ci,
               "shrink_weight": 0.0 if fit["boundary"] else float(r["n"] / (r["n"] + a + b))}
        if cat == "PIT_ANY":
            rr = rng.beta(ta, tb, DRAWS)
            bb = rng.beta(0.5 + yb, 0.5 + nb - yb, DRAWS)
            s = ledger.summarise_draws((rr - (1 - q) * bb) / q)
            row |= {"corrected_median": s["median"], "corrected_ci90": s["ci90"]}
        rows.append(row)
    obs, p = ledger.permutation_homogeneity(det["team_l"].to_numpy(), det["label"].to_numpy(), REPS_PERM, rng)
    return fit, rows, {"chi2": obs, "p": p, "n_teams": int(len(g))}


def plot_validation(rec, path):
    fig, ax = plt.subplots(figsize=(7, 5))
    t = np.array([r["theta"] for r in rec])
    ax.plot([0.2, 1.0], [0.2, 1.0], color="#9c9c9c", lw=1, ls="--", label="recovered = true")
    ax.vlines(t, [r["median_q05"] for r in rec], [r["median_q95"] for r in rec], color="#257de0", lw=3,
              label="5-95% of recovered medians")
    ax.scatter(t, [r["median_q50"] for r in rec], color="#257de0", s=60, zorder=3, label="median of recovered medians")
    for r in rec:
        ax.text(r["theta"] + 0.02, r["median_q50"], f"coverage {r['coverage']:.3f}\nbias {r['bias_median']:+.3f}",
                fontsize=8, va="center", color="#191919")
    ax.set_xlim(0.2, 1.0)
    ax.set_ylim(0.2, 1.0)
    ax.set_xlabel("True credibility of real pit claims θ (-)")
    ax.set_ylabel("Corrected estimate (-)")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.grid(color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    ax.set_title(f"Misclassification correction recovers θ at the measured sizes (n = 38, q = 0.839, n_b = 8)\n"
                 f"synthetic · {REPS_SIM} replicates per θ", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_engineering(teams, pooled, raw, path):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 6), gridspec_kw={"width_ratios": [1.2, 1]})
    t = sorted([r for r in teams if r["category"] == "PIT_ANY"], key=lambda r: r["corrected_median"])
    y = np.arange(len(t))
    a1.axvspan(*pooled["ci90"], color="#9c9c9c", alpha=0.15, label="pooled corrected, 90%")
    a1.axvline(pooled["median"], color="#666666", lw=1)
    a1.hlines(y, [r["corrected_ci90"][0] for r in t], [r["corrected_ci90"][1] for r in t], color="#257de0", lw=2.5)
    a1.scatter([r["corrected_median"] for r in t], y, color="#257de0", s=45, zorder=3, label="team, corrected (90%)")
    a1.set_yticks(y, [f"{r['team']} (n={r['n']}, weight {r['shrink_weight']:.2f})" for r in t], fontsize=8)
    a1.set_xlim(0, 1)
    a1.set_xlabel("Credibility of pit claims (share followed by a stop, corrected) (-)")
    a1.set_title("Ledger: PIT_ANY by team; weight = share of the estimate from the team's own claims", fontsize=9)
    a1.legend(fontsize=8, frameon=False, loc="lower right")
    a1.grid(axis="x", color="#e6e6e6", lw=0.8)
    a1.set_axisbelow(True)
    keys = [(c, e) for c in CATS for e in ("2023-2024", "2025-2026")]
    keys = [k for k in keys if raw.get(f"{k[0]}|{k[1]}")]
    yy = np.arange(len(keys))[::-1]
    cols = {"2023-2024": "#257de0", "2025-2026": "#f47230"}
    for yv, (c, e) in zip(yy, keys):
        r = raw[f"{c}|{e}"]
        a2.hlines(yv, *r["ci90"], color=cols[e], lw=2.5)
        a2.scatter(r["median"], yv, color=cols[e], s=45, zorder=3)
    a2.set_yticks(yy, [f"{c} {e} ({raw[f'{c}|{e}']['y']}/{raw[f'{c}|{e}']['n']})" for c, e in keys], fontsize=8)
    a2.set_xlim(0, 1)
    a2.set_xlabel("Raw credibility, 90% interval (-)")
    a2.set_title("Raw credibility by category and era (STAY_OUT: no stop followed)", fontsize=9)
    a2.grid(axis="x", color="#e6e6e6", lw=0.8)
    a2.set_axisbelow(True)
    fig.suptitle(f"Credibility ledger · measured · {SEASON_TAG}\n{SAMPLE_TAG} · 'contradicted by the data', "
                 f"not a judgement of intent", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    d = pd.read_parquet(LABELS)
    tab_hash = batch.table_sha256(d.assign(reason=d["reason"].astype(str)),
                                  ["source_id", "category", "label", "reason"])
    q = float(json.loads(PIT_ANY_SCORE.read_text())["precision"])
    fh = json.loads(OUTCOMES.read_text())["report"]["q1_sets"]["false_hits"]
    yb, nb = int(fh["corroborated"]), int(fh["determined"])
    d["team_l"] = phrases.team_lineage(d["team"])
    d["era"] = d["season"].map(ERAS)
    rng = np.random.default_rng(SEED)

    raw = {}
    for c in CATS:
        dc = d[d["category"] == c]
        for key, g in [(c, dc)] + [(f"{c}|{e}", dc[dc["era"] == e]) for e in ("2023-2024", "2025-2026")]:
            y, n = counts(g)
            if n:
                med, ci = ledger.beta_summary(y, n)
                medu, ciu = ledger.beta_summary(y, n, prior=1.0)
                raw[key] = {"y": y, "n": n, "median": med, "ci90": ci, "uniform_prior": {"median": medu, "ci90": ciu}}

    corr = {}
    for key in ("PIT_ANY", "PIT_ANY|2023-2024", "PIT_ANY|2025-2026"):
        r = raw[key]
        th = ledger.corrected_draws(r["y"], r["n"], yb, nb, q, DRAWS, rng)
        corr[key] = ledger.summarise_draws(th)
    pooled = corr["PIT_ANY"]

    teams, fits, hetero = [], {}, {}
    for c in TEAM_CATS:
        fit, rows, h = team_cells(d, c, q, yb, nb, rng)
        teams += rows
        fits[c], hetero[c] = fit, h

    a = raw["PIT_ANY|2023-2024"]
    b = raw["PIT_ANY|2025-2026"]
    era_p = float(stats.fisher_exact([[a["y"], a["n"] - a["y"]], [b["y"], b["n"] - b["y"]]])[1])

    dp = d[(d["category"] == "PIT_ANY") & (d["label"] != "excluded")]
    yh, nh = counts(dp[dp["season"] <= 2025])
    y26, n26 = counts(dp[dp["season"] == 2026])
    pp = {str(a0): dict(zip(("median", "ci90"), ledger.power_prior(yh, nh, y26, n26, a0))) for a0 in A0}

    rec = [ledger.recovery(t, raw["PIT_ANY"]["n"], q, yb / nb, nb, REPS_SIM, DRAWS_SIM, rng) for t in THETA_GRID]

    pit_rows = [r for r in teams if r["category"] == "PIT_ANY"]
    checks = {
        "C1": pooled["median"],
        "C2": pooled["outside_01"],
        "C3": float((pooled["ci90"][1] - pooled["ci90"][0]) - (raw["PIT_ANY"]["ci90"][1] - raw["PIT_ANY"]["ci90"][0])),
        "C4": hetero["PIT_ANY"]["p"],
        "C5": float(np.median([r["shrink_weight"] for r in pit_rows])),
        "C6": float(min(r["coverage"] for r in rec)),
        "C6_max": float(max(r["coverage"] for r in rec)),
    }
    c6 = all(within("C6", r["coverage"]) for r in rec)

    FIGURES.mkdir(exist_ok=True)
    plot_validation(rec, FIG_VAL)
    plot_engineering(teams, pooled, raw, FIG_ENG)
    pd.DataFrame(teams).to_csv(TEAMS_CSV, index=False)
    report = {"labels_sha256": tab_hash, "q": q, "b": {"y": yb, "n": nb}, "raw": raw, "corrected": corr,
              "eb_fit": fits, "heterogeneity": hetero, "era_fisher_p": era_p,
              "power_prior_2026": {"history": [yh, nh], "2026": [y26, n26], "posteriors": pp},
              "recovery": rec, "checks": checks}
    prov = {"seed": SEED, "draws": DRAWS, "reps_perm": REPS_PERM, "reps_sim": REPS_SIM,
            "python_version": platform.python_version(), "pandas_version": pd.__version__,
            "season_tag": SEASON_TAG, "sample_tag": SAMPLE_TAG}
    OUT.write_text(json.dumps({"report": report, "provenance": prov}, indent=2, default=float))

    print(f"labels table sha256 {tab_hash}")
    print(f"q {q:.3f}, b {yb}/{nb}")
    for k, r in raw.items():
        print(f"raw {k:<22} {r['y']:>2}/{r['n']:<2}  median {r['median']:.3f}  90% [{r['ci90'][0]:.3f}, {r['ci90'][1]:.3f}]")
    for k, s in corr.items():
        print(f"corrected {k:<18} median {s['median']:.3f}  90% [{s['ci90'][0]:.3f}, {s['ci90'][1]:.3f}]  "
              f"outside [0,1] {s['outside_01']:.3f}")
    for c in TEAM_CATS:
        f = fits[c]
        print(f"EB {c}: alpha {f['alpha']:.2f}, beta {f['beta']:.2f} (s = {f['s']:.1f}, boundary {f['boundary']}, "
              f"converged {f['converged']}); heterogeneity chi2 {hetero[c]['chi2']:.2f}, p {hetero[c]['p']:.3f}, "
              f"teams {hetero[c]['n_teams']}")
    print(f"era Fisher p (PIT_ANY 2023-2024 vs 2025-2026): {era_p:.3f}")
    print("2026 PIT_ANY with history weight a0: " +
          ", ".join(f"{k}: {v['median']:.3f} [{v['ci90'][0]:.3f}, {v['ci90'][1]:.3f}]" for k, v in pp.items()))
    for r in rec:
        print(f"recovery theta {r['theta']}: bias {r['bias_median']:+.3f}, coverage {r['coverage']:.3f}")
    print(f"C1 corrected PIT_ANY median: {checks['C1']:.3f}  {BRACKETS['C1']}  {'PASS' if within('C1', checks['C1']) else 'FAIL'}")
    print(f"C2 share of draws outside [0,1]: {checks['C2']:.3f}  {BRACKETS['C2']}  {'PASS' if within('C2', checks['C2']) else 'FAIL'}")
    print(f"C3 corrected interval wider than raw by {checks['C3']:+.3f}  (>= 0)  {'PASS' if checks['C3'] >= 0 else 'FAIL'}")
    print(f"C4 team heterogeneity p: {checks['C4']:.3f}  {BRACKETS['C4']}  {'PASS' if within('C4', checks['C4']) else 'FAIL'}")
    print(f"C5 median team shrinkage weight: {checks['C5']:.3f}  {BRACKETS['C5']}  {'PASS' if within('C5', checks['C5']) else 'FAIL'}")
    print(f"C6 recovery coverage, all theta: {checks['C6']:.3f} to {checks['C6_max']:.3f}  {BRACKETS['C6']}  {'PASS' if c6 else 'FAIL'}")
    print(f"wrote {OUT.relative_to(ROOT)}, {TEAMS_CSV.relative_to(ROOT)}, {FIG_VAL.relative_to(ROOT)}, {FIG_ENG.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
