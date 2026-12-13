import argparse
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rcl import transcribe, wer

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "interim" / "wer_sample.parquet"
HAND = ROOT / "data" / "interim" / "wer_hand.csv"
WER_AUDIO = ROOT / "data" / "interim" / "wer_audio"
INTERIM = ROOT / "data" / "interim"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
FREEZE = RESULTS / "wer_hand_freeze.json"
THROUGHPUT = RESULTS / "transcribe_throughput.json"

N_BOOT = 2000
SEED = 4027
SEASON_TAG = "2018-2025 history, R26 rounds 1-12"
SAMPLE_TAG = "broadcast radio sample"

BRACKETS = {
    "A1": (0.90, None),
    "A2": (0.15, 0.35),
    "A3": (20, 60),
    "A4": (None, 0.15),
}


def within(cid, value):
    lo, hi = BRACKETS[cid]
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return False
    return (lo is None or value >= lo) and (hi is None or value <= hi)


def score(df):
    rows = []
    for r in df.itertuples():
        ref, hyp = wer.normalise(r.text_hand), wer.normalise(r.text_model)
        s, d, i = wer.edit_counts(ref, hyp)
        kh, km = wer.keyword_counts(ref), wer.keyword_counts(hyp)
        row = {"wid": r.wid, "n_ref": len(ref), "sub": s, "del": d, "ins": i, "err": s + d + i}
        for k in wer.KEYWORDS:
            row[f"kw_hand_{k}"], row[f"kw_model_{k}"] = kh[k], km[k]
            row[f"kw_hit_{k}"] = min(kh[k], km[k])
        rows.append(row)
    return pd.DataFrame(rows)


def keyword_table(sc):
    out = {}
    for k in list(wer.KEYWORDS) + ["all"]:
        ks = list(wer.KEYWORDS) if k == "all" else [k]
        hit = int(sum(sc[f"kw_hit_{x}"].sum() for x in ks))
        hand = int(sum(sc[f"kw_hand_{x}"].sum() for x in ks))
        model = int(sum(sc[f"kw_model_{x}"].sum() for x in ks))
        out[k] = {"hand": hand, "model": model, "hit": hit,
                  "recall": hit / hand if hand else float("nan"),
                  "recall_90ci": wer.wilson(hit, hand),
                  "precision": hit / model if model else float("nan")}
    return out


def group_wer(sc, by):
    out = {}
    for key, g in sc.groupby(by):
        lo, hi = wer.bootstrap_ratio(g["err"], g["n_ref"], N_BOOT, SEED)
        out[str(key)] = {"n_clips": int(len(g)), "n_ref": int(g["n_ref"].sum()),
                         "wer": float(g["err"].sum() / g["n_ref"].sum()), "ci90": [lo, hi]}
    return out


def plot_validation(sc, kw, model, path):
    has_kw = sc[[f"kw_hand_{k}" for k in wer.KEYWORDS]].sum(axis=1) > 0
    clip_wer = sc["err"] / sc["n_ref"].where(sc["n_ref"] > 0)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14, 4.5))
    bins = np.linspace(0, max(1.0, float(np.nanmax(clip_wer))), 21)
    ax1.hist(clip_wer[~has_kw].dropna(), bins=bins, color="#4C72B0")
    ax1.set_title("Clips without strategy keywords", fontsize=9)
    ax2.hist(clip_wer[has_kw].dropna(), bins=bins, color="#C44E52")
    ax2.set_title("Clips with strategy keywords", fontsize=9)
    for ax in (ax1, ax2):
        ax.set_xlabel("Per-clip word error rate (fraction)")
        ax.set_ylabel("Clips (count)")
    names = list(wer.KEYWORDS) + ["all"]
    rec = [kw[k]["recall"] for k in names]
    err = np.array([[kw[k]["recall"] - kw[k]["recall_90ci"][0] for k in names],
                    [kw[k]["recall_90ci"][1] - kw[k]["recall"] for k in names]])
    ax3.bar(names, rec, yerr=np.clip(np.nan_to_num(err), 0, None), capsize=3,
            color=["#55A868" if k != "all" else "#C44E52" for k in names])
    ax3.axhline(BRACKETS["A1"][0], color="k", ls="--", lw=1, label="gate 0.90")
    for x, k in enumerate(names):
        ax3.text(x, 0.02, f"n={kw[k]['hand']}", ha="center", fontsize=7)
    ax3.set_ylim(0, 1.05)
    ax3.set_ylabel("Keyword recall (fraction, 90% Wilson interval)")
    ax3.legend(fontsize=8)
    fig.suptitle(f"Transcription accuracy against blind hand transcripts, faster-whisper {model} int8\n"
                 f"measured · {SEASON_TAG} · {SAMPLE_TAG}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_engineering(by_year, by_team, model, path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5), gridspec_kw={"width_ratios": [1, 1.4]})
    for ax, d, xl in ((ax1, by_year, "Season"), (ax2, by_team, "Team (2023 on)")):
        keys = list(d)
        y = [d[k]["wer"] for k in keys]
        e = np.array([[d[k]["wer"] - d[k]["ci90"][0] for k in keys],
                      [d[k]["ci90"][1] - d[k]["wer"] for k in keys]])
        ax.errorbar(range(len(keys)), y, yerr=np.clip(np.nan_to_num(e), 0, None), fmt="o", color="#4C72B0",
                    capsize=3)
        ax.set_xticks(range(len(keys)), [f"{k}\n(n={d[k]['n_clips']})" for k in keys],
                      rotation=45 if ax is ax2 else 0, fontsize=7, ha="right" if ax is ax2 else "center")
        ax.axhspan(*BRACKETS["A2"], color="0.9", zorder=0, label="pre-registered overall bracket")
        ax.set_xlabel(xl)
        ax.set_ylabel("Word error rate (fraction, 90% bootstrap interval)")
        ax.legend(fontsize=8)
    fig.suptitle(f"Word error rate by season and team, faster-whisper {model} int8\n"
                 f"measured · {SEASON_TAG} · {SAMPLE_TAG}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="small", choices=["small", "medium"])
    model_name = ap.parse_args().model
    if model_name == "medium":
        prev = json.loads((RESULTS / "transcribe_accuracy_small.json").read_text())
        if prev["gate_pass"]:
            raise SystemExit("small passed the gate; medium is not run")

    freeze = json.loads(FREEZE.read_text())
    if hashlib.sha256(HAND.read_bytes()).hexdigest() != freeze["sha256"]:
        raise SystemExit("hand transcripts differ from the frozen file")
    threads = json.loads(THROUGHPUT.read_text())["report"]["chosen_cpu_threads"]
    settings = dict(transcribe.SETTINGS, model=model_name)

    s = pd.read_parquet(SAMPLE)
    s = s[s["usable"] & s["set"].isin(freeze["sets"])]
    hand = pd.read_csv(HAND, dtype={"text": str}, keep_default_na=False)
    hand["unintelligible"] = hand["unintelligible"].astype(str) == "True"
    s = s.merge(hand[["wid", "text", "unintelligible"]].rename(columns={"text": "text_hand"}),
                on="wid", how="inner", validate="one_to_one")

    m = transcribe.load_model(threads, settings)
    s["text_model"] = [transcribe.transcribe_one(m, transcribe.decode((WER_AUDIO / f"{w}.mp3").read_bytes()),
                                                 settings)["text"] for w in s["wid"]]
    s[["wid", "text_model"]].to_parquet(INTERIM / f"wer_model_{model_name}.parquet", index=False)

    scored = s[~s["unintelligible"]]
    sc = score(scored).merge(scored[["wid", "set", "season", "team", "duration_s"]], on="wid")
    kw = keyword_table(sc)
    kw_main = keyword_table(sc[sc["set"] == "main"])
    overall = float(sc["err"].sum() / sc["n_ref"].sum())
    overall_ci = wer.bootstrap_ratio(sc["err"], sc["n_ref"], N_BOOT, SEED)

    values = {
        "A1": kw["all"]["recall"],
        "A2": overall,
        "A3": kw_main["all"]["hand"],
        "A4": float(s["unintelligible"].mean()),
    }
    checks = [{"id": c, "value": v, "bracket": BRACKETS[c], "pass": bool(within(c, v))}
              for c, v in values.items()]
    gate_pass = checks[0]["pass"]
    by_year = group_wer(sc, "season")
    by_team = group_wer(sc[sc["season"] >= 2023].dropna(subset=["team"]), "team")
    has_kw = sc[[f"kw_hand_{k}" for k in wer.KEYWORDS]].sum(axis=1) > 0
    report = {
        "n_clips": int(len(s)), "n_scored": int(len(sc)), "sets": freeze["sets"],
        "wer_overall": overall, "wer_overall_ci90": overall_ci,
        "error_split": {k: int(sc[k].sum()) for k in ("sub", "del", "ins")},
        "n_ref_words": int(sc["n_ref"].sum()),
        "keywords": kw, "keywords_main_only": kw_main,
        "wer_keyword_clips": float(sc.loc[has_kw, "err"].sum() / max(sc.loc[has_kw, "n_ref"].sum(), 1)),
        "wer_other_clips": float(sc.loc[~has_kw, "err"].sum() / max(sc.loc[~has_kw, "n_ref"].sum(), 1)),
        "wer_by_season": by_year, "wer_by_team_2023_on": by_team,
        "cpu_threads": threads,
    }
    provenance = {
        "hand_sha256": freeze["sha256"], "hand_frozen_utc": freeze["frozen_utc"],
        "python_version": platform.python_version(), "pandas_version": pd.__version__,
        "faster_whisper_version": version("faster-whisper"), "ctranslate2_version": version("ctranslate2"),
        "av_version": version("av"), "whisper_settings": settings,
        "bootstrap": {"n": N_BOOT, "seed": SEED}, "season_tag": SEASON_TAG, "sample": SAMPLE_TAG,
    }

    sc.to_csv(RESULTS / f"transcribe_accuracy_{model_name}_per_clip.csv", index=False)
    (RESULTS / f"transcribe_accuracy_{model_name}.json").write_text(json.dumps(
        {"checks": checks, "gate_pass": gate_pass, "report": report, "provenance": provenance},
        indent=2, default=str))
    plot_validation(sc, kw, model_name, FIGURES / f"transcribe_accuracy_{model_name}_wer.png")
    plot_engineering(by_year, by_team, model_name,
                     FIGURES / f"transcribe_accuracy_{model_name}_by_season_team.png")

    for c in checks:
        print(f"{c['id']:<3} {'PASS' if c['pass'] else 'FAIL'}  value={c['value']}  bracket={c['bracket']}")
    for k, v in kw.items():
        print(f"  {k:<9} recall={v['recall']:.3f}  hit={v['hit']}/{v['hand']}  model={v['model']}")
    print(f"WER={overall:.3f}  90% CI={overall_ci[0]:.3f}-{overall_ci[1]:.3f}")
    print(f"GATE (keyword recall >= 0.90) {'PASS' if gate_pass else 'FAIL'} for {model_name}")


if __name__ == "__main__":
    main()
