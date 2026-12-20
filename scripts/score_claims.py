import hashlib
import json
import platform
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rcl import audio, batch, claims, lexicon

ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data" / "interim"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
TRANSCRIPTS = INTERIM / "transcripts_medium.parquet"
CLAIMS = INTERIM / "claims_lexicon.parquet"
SAMPLE = INTERIM / "claims_sample.parquet"
LABELS = INTERIM / "claims_labels.csv"
FREEZE = RESULTS / "claims_label_freeze.json"
EXTRACT = RESULTS / "claims_extract.json"
OUT = RESULTS / "claims_score.json"
SCORED = INTERIM / "claims_scored.parquet"
FIG = FIGURES / "claims_score_confusion.png"

TRANSCRIPT_SHA256 = "af2df60aeb719aa8b3de7af5906d3470637c3833e957c81e8f36e5f713f03997"
CATS = list(lexicon.CATEGORIES)
SEED = 6211
N_BOOT = 2000
SEASON_TAG = "2023-2025 history, R26 rounds 1-12"
SAMPLE_TAG = "broadcast radio sample"
GATE = [("PIT_NOW", "recall", 0.85), ("PIT_NOW", "precision", 0.80), ("PIT_FUTURE", "recall", 0.85),
        ("PIT_FUTURE", "precision", 0.80), ("TYRE_NEG", "recall", 0.70)]
BRACKETS = {"K1": (0.10, 0.25), "K2": (20, None), "K3": (0.80, None), "K4": (None, 0.10)}
LABELS_K = {
    "K1": "Share of scored labelled clips marked unintelligible",
    "K2": "True PIT_NOW clips, intelligible main set",
    "K3": "PIT_NOW precision within A1 (unweighted, both halves)",
    "K4": "Weighted share of true clip-category claims in stratum D",
}


def within(cid, v):
    lo, hi = BRACKETS[cid]
    return v is not None and np.isfinite(v) and (lo is None or v >= lo) and (hi is None or v <= hi)


def read_labels():
    lab = pd.read_csv(LABELS, dtype={"speakers": str}, keep_default_na=False)
    for c in ["unintelligible"] + CATS:
        lab[c] = lab[c].astype(str) == "True"
    return lab


def load():
    if OUT.exists():
        sys.exit(f"STOP: {OUT} exists; the frozen labels are scored once")
    freeze = json.loads(FREEZE.read_text())
    if hashlib.sha256(LABELS.read_bytes()).hexdigest() != freeze["sha256"]:
        sys.exit("STOP: label file hash differs from results/claims_label_freeze.json")
    ext = json.loads(EXTRACT.read_text())
    if lexicon.spec_sha256() != ext["report"]["lexicon_sha256"]:
        sys.exit("STOP: lexicon differs from the one used for the claims table")
    c = pd.read_parquet(CLAIMS)
    if batch.table_sha256(c, ["source_id"] + CATS) != ext["report"]["claims_sha256"]:
        sys.exit("STOP: claims table hash differs from results/claims_extract.json")
    t = pd.read_parquet(TRANSCRIPTS, columns=["source_id", "ok", "text", "n_tokens"])
    if batch.table_sha256(t, ["source_id", "ok", "text", "n_tokens"]) != TRANSCRIPT_SHA256:
        sys.exit("STOP: transcript hash differs from the reference")

    s = pd.read_parquet(SAMPLE)
    s = s[s["usable"]]
    audio.assert_sealed(s)
    used = s[s["set"].isin(freeze["sets"])].reset_index(drop=True)
    lab = read_labels()
    missing = sorted(set(used["lid"]) - set(lab["lid"]))
    if missing:
        sys.exit(f"STOP: {len(missing)} scored clips have no label, first {missing[:5]}")

    df = used.merge(lab, on="lid", how="left", validate="one_to_one")
    df = df.rename(columns={k: f"true_{k}" for k in CATS})
    pred = c[["source_id"] + CATS].rename(columns={k: f"pred_{k}" for k in CATS})
    df = df.merge(pred, on="source_id", how="left", validate="one_to_one")
    if df[[f"pred_{k}" for k in CATS]].isna().any().any():
        sys.exit("STOP: scored clips missing from the claims table")
    df = df.merge(t[["source_id", "text"]], on="source_id", how="left", validate="one_to_one")
    df["empty_transcript"] = lexicon.normalised(df["text"]).eq("").to_numpy()
    df = df.drop(columns="text")

    drawn = df["n_main_h"] + (df["n_reserve_h"] if "reserve" in freeze["sets"] else 0)
    if not (df.groupby("key")["lid"].transform("size") == drawn).all():
        sys.exit("STOP: scored clips per stratum differ from the drawn allocation")
    df["census"] = (drawn == df["N_h"]).to_numpy()

    main_int = df[(df["set"] == "main") & ~df["unintelligible"]]
    all_int = df[~df["unintelligible"]]
    k_main = {k: int(main_int[f"true_{k}"].sum()) for k in ("PIT_NOW", "PIT_FUTURE")}
    k_used = {k: int(all_int[f"true_{k}"].sum()) for k in ("PIT_NOW", "PIT_FUTURE")}
    if k_main != freeze["pit_positives_main"] or k_used != freeze["pit_positives_used"]:
        sys.exit("STOP: pit-claim counts differ from the freeze record")
    return df, freeze, ext


def estimate(d):
    out = {}
    for cat in CATS:
        p, r = claims.precision_recall(d, cat, key="key")
        (plo, phi), (rlo, rhi) = claims.bootstrap_pr(d, cat, N_BOOT, SEED, key="key")
        x = d[f"pred_{cat}"].astype(bool)
        y = d[f"true_{cat}"].astype(bool)
        per = d.assign(tp=x & y, fp=x & ~y, fn=~x & y).groupby("key")[["tp", "fp", "fn"]].sum()
        out[cat] = {
            "precision": p, "precision_ci90": [plo, phi], "recall": r, "recall_ci90": [rlo, rhi],
            "weighted": claims.weighted_confusion(d, cat, key="key"),
            "unweighted": {"tp": int((x & y).sum()), "fp": int((x & ~y).sum()), "fn": int((~x & y).sum()),
                           "tn": int((~x & ~y).sum())},
            "per_stratum": {k: {m: int(v) for m, v in row.items()} for k, row in per.iterrows()},
            "precision_outside_ci90": bool(np.isfinite(p) and not plo <= p <= phi),
            "recall_outside_ci90": bool(np.isfinite(r) and not rlo <= r <= rhi),
        }
    return out


def sensitivity_no_speech(df):
    d = df.copy()
    move = d["unintelligible"] & d["empty_transcript"]
    d.loc[move, "unintelligible"] = False
    d = d[~d["unintelligible"]]
    out = {"n_moved": int(move.sum())}
    for cat in sorted({g[0] for g in GATE}):
        p, r = claims.precision_recall(d, cat, key="key")
        out[cat] = {"precision": p, "recall": r}
    return out


def plot_validation(est, path):
    fig = plt.figure(figsize=(13, 9))
    gs = fig.add_gridspec(3, 4, height_ratios=[1, 1, 1.25], hspace=0.55, wspace=0.35)
    shade = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#ffffff", "#84b9f3", "#1757ac"])
    for i, cat in enumerate(CATS):
        ax = fig.add_subplot(gs[i // 4, i % 4])
        w, u = est[cat]["weighted"], est[cat]["unweighted"]
        m = np.array([[w["tp"], w["fp"]], [w["fn"], w["tn"]]])
        n = np.array([[u["tp"], u["fp"]], [u["fn"], u["tn"]]])
        ax.imshow(np.log10(m + 1), cmap=shade, vmin=0, vmax=np.log10(7000))
        for (a, b), v in np.ndenumerate(m):
            ax.text(b, a, f"{v:,.0f}\n(n={n[a, b]})", ha="center", va="center", fontsize=8,
                    color="white" if v > 600 else "#191919")
        ax.set_xticks([0, 1], ["label yes", "label no"], fontsize=8)
        ax.set_yticks([0, 1], ["lexicon yes", "lexicon no"], fontsize=8)
        ax.set_title(cat, fontsize=9)
    note = fig.add_subplot(gs[1, 3])
    note.axis("off")
    note.text(0, 0.9, "Cells: estimated pool clips\n(stratified weights N_h / n_h);\n"
                      "n = labelled clips in the cell.\nRows: lexicon; columns: hand label.\n"
                      "Shading: log10 of the estimate.", fontsize=8, va="top", color="#666666")
    ax = fig.add_subplot(gs[2, :])
    xs = np.arange(len(CATS))
    for off, metric, col in ((-0.12, "precision", "#257de0"), (0.12, "recall", "#f47230")):
        v = np.array([est[c][metric] for c in CATS], float)
        lo = np.array([est[c][f"{metric}_ci90"][0] for c in CATS], float)
        hi = np.array([est[c][f"{metric}_ci90"][1] for c in CATS], float)
        yerr = [np.clip(np.nan_to_num(v - lo), 0, None), np.clip(np.nan_to_num(hi - v), 0, None)]
        ax.errorbar(xs + off, v, yerr=yerr, fmt="o", ms=8,
                    color=col, ecolor=col, elinewidth=2, capsize=0, label=f"{metric} (90% bootstrap interval)")
    for cat, metric, thr in GATE:
        k = CATS.index(cat)
        off = -0.12 if metric == "precision" else 0.12
        ax.hlines(thr, k + off - 0.1, k + off + 0.1, color="#191919", lw=2)
    ax.plot([], [], color="#191919", lw=2, label="gate threshold")
    ax.set_xticks(xs, CATS, fontsize=9)
    ax.text(1.0, -0.14, "A point outside its interval is drawn with the bar stopping at the point.",
            transform=ax.transAxes, ha="right", fontsize=7, color="#666666")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Estimate over the pool (-)")
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False)
    fig.suptitle(f"Lexicon {lexicon.VERSION} against blind hand labels, stratified estimates\n"
                 f"measured · {SEASON_TAG} · {SAMPLE_TAG}", fontsize=10)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    df, freeze, ext = load()
    unint = df[df["unintelligible"]]
    d = df[~df["unintelligible"]].reset_index(drop=True)
    empty_strata = sorted(set(df["key"]) - set(d["key"]))

    est = estimate(d)
    halves = {h: estimate(d[d["half"] == h].reset_index(drop=True)) for h in ("H1", "H2")}

    a1 = d[d["stratum"] == "A1"]
    k = {
        "K1": float(len(unint) / len(df)),
        "K2": float(((d["set"] == "main") & d["true_PIT_NOW"]).sum()),
        "K3": float(a1["true_PIT_NOW"].mean()) if len(a1) else float("nan"),
        "K4": claims.claim_share_in(d, CATS, d["stratum"].eq("D"), key="key"),
    }
    k_main_unint = float(unint["set"].eq("main").sum() / df["set"].eq("main").sum())
    gate = []
    for cat, metric, thr in GATE:
        v = est[cat][metric]
        lo, hi = est[cat][f"{metric}_ci90"]
        gate.append({"category": cat, "metric": metric, "threshold": thr, "value": v, "ci90": [lo, hi],
                     "pass": bool(np.isfinite(v) and v >= thr),
                     "interval_includes_threshold": bool(np.isfinite(lo) and lo < thr <= hi)})
    gate_pass = all(g["pass"] for g in gate)

    spk = claims.speaker_counts(d, CATS)
    report = {
        "sets": freeze["sets"], "n_scored": int(len(df)), "n_intelligible": int(len(d)),
        "n_unintelligible": int(len(unint)),
        "unintelligible_by_stratum": {kk: int(v) for kk, v in unint["key"].value_counts().sort_index().items()},
        "unintelligible_empty_transcript": int(unint["empty_transcript"].sum()),
        "strata_with_no_intelligible_clip": empty_strata,
        "census_strata": sorted(df.loc[df["census"], "key"].unique().tolist()),
        "census_strata_with_unintelligible": sorted(set(unint.loc[unint["census"], "key"])),
        "stratum_N": {kk: int(v) for kk, v in df.groupby("key")["N_h"].first().items()},
        "stratum_n_intelligible": {kk: int(v) for kk, v in d["key"].value_counts().sort_index().items()},
        "estimates_pool": est, "estimates_by_half": halves,
        "checks": k, "k1_main_set_only": k_main_unint,
        "gate": gate, "gate_pass": gate_pass,
        "speakers": spk,
        "sensitivity_no_speech_as_other": sensitivity_no_speech(df),
    }
    prov = dict(ext.get("provenance", {}))
    prov.update({"lexicon_version": lexicon.VERSION, "lexicon_sha256": lexicon.spec_sha256(),
                 "claims_sha256": ext["report"]["claims_sha256"], "labels_sha256": freeze["sha256"],
                 "seed": SEED, "n_boot": N_BOOT, "python_version": platform.python_version(),
                 "pandas_version": pd.__version__, "numpy_version": np.__version__,
                 "season_tag": SEASON_TAG, "sample_tag": SAMPLE_TAG})

    FIGURES.mkdir(exist_ok=True)
    plot_validation(est, FIG)
    cols = ["lid", "set", "key", "half", "stratum", "N_h", "census", "unintelligible", "empty_transcript"]
    df[cols + [f"pred_{c}" for c in CATS] + [f"true_{c}" for c in CATS]].to_parquet(SCORED, index=False)
    OUT.write_text(json.dumps({"report": report, "provenance": prov}, indent=2, default=float))

    print(f"scored {len(df)} clips ({'+'.join(freeze['sets'])}), intelligible {len(d)}, "
          f"unintelligible {len(unint)} (empty transcript {int(unint['empty_transcript'].sum())})")
    if empty_strata:
        print(f"strata with no intelligible clip (dropped): {empty_strata}")
    print(f"{'category':<11} {'precision':>9} {'90% CI':>15} {'recall':>8} {'90% CI':>15}   unweighted tp/fp/fn")
    for cat in CATS:
        e = est[cat]
        u = e["unweighted"]
        print(f"{cat:<11} {e['precision']:9.3f}  [{e['precision_ci90'][0]:.3f}, {e['precision_ci90'][1]:.3f}] "
              f"{e['recall']:8.3f}  [{e['recall_ci90'][0]:.3f}, {e['recall_ci90'][1]:.3f}]   "
              f"{u['tp']}/{u['fp']}/{u['fn']}"
              f"{'  (precision outside its interval)' if e['precision_outside_ci90'] else ''}"
              f"{'  (recall outside its interval)' if e['recall_outside_ci90'] else ''}")
    for cid in ("K1", "K2", "K3", "K4"):
        print(f"{cid} {LABELS_K[cid]}: {k[cid]:.3f}  {BRACKETS[cid]}  {'PASS' if within(cid, k[cid]) else 'FAIL'}")
    for g in gate:
        flag = "  (interval includes threshold)" if g["interval_includes_threshold"] else ""
        print(f"GATE {g['category']} {g['metric']} {g['value']:.3f} >= {g['threshold']}  "
              f"{'PASS' if g['pass'] else 'FAIL'}{flag}")
    print(f"GATE overall: {'PASS' if gate_pass else 'FAIL'}")
    print(f"wrote {OUT.relative_to(ROOT)}, {FIG.relative_to(ROOT)}, {SCORED.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
