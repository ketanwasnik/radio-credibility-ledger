import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from rcl import wer

ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data" / "interim"
RESULTS = ROOT / "results"
HAND = INTERIM / "wer_hand.csv"
LOOP_REPEAT = 4  # ASSUMED: a 3-word sequence seen 4 or more times in one clip marks a loop
TOP = 15


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="small", choices=["small", "medium"])
    model_name = ap.parse_args().model

    sc = pd.read_csv(RESULTS / f"transcribe_accuracy_{model_name}_per_clip.csv")
    hand = pd.read_csv(HAND, dtype={"text": str}, keep_default_na=False)
    mt = pd.read_parquet(INTERIM / f"wer_model_{model_name}.parquet")
    d = sc.merge(hand[["wid", "text"]], on="wid").merge(mt, on="wid")

    rows = []
    for r in d.itertuples():
        hyp = wer.normalise(r.text_model)
        ref_gap = wer.normalise_with_gaps(r.text)
        s, dl, i = wer.edit_counts_gap(ref_gap, hyp)
        rows.append({"wid": r.wid, "n_inaudible": ref_gap.count(wer.GAP), "n_hyp": len(hyp),
                     "gap_sub": s, "gap_del": dl, "gap_ins": i,
                     "max_3gram_repeat": wer.max_ngram_repeat(hyp, 3)})
    x = d.drop(columns=["text", "text_model"]).merge(pd.DataFrame(rows), on="wid")
    x["hyp_words_per_s"] = x["n_hyp"] / x["duration_s"]
    x["ref_words_per_s"] = x["n_ref"] / x["duration_s"]
    x["loop"] = x["max_3gram_repeat"] >= LOOP_REPEAT
    x["clip_wer"] = x["err"] / x["n_ref"].where(x["n_ref"] > 0)

    ins_sorted = x["ins"].sort_values(ascending=False)
    n_ref = int(x["n_ref"].sum())
    gap_err = int(x[["gap_sub", "gap_del", "gap_ins"]].sum().sum())
    no_loop = x[~x["loop"]]
    miss_cols = [c for c in x.columns if c.startswith("kw_hand_")]
    misses = []
    for c in miss_cols:
        k = c[len("kw_hand_"):]
        m = x[x[f"kw_hit_{k}"] < x[c]]
        misses += [{"wid": r["wid"], "keyword": k, "hand": int(r[c]), "model": int(r[f"kw_model_{k}"]),
                    "n_hyp": int(r["n_hyp"]), "loop": bool(r["loop"]), "season": int(r["season"])}
                   for _, r in m.iterrows()]

    out = {
        "n_scored": int(len(x)),
        "words": {"ref": n_ref, "hyp": int(x["n_hyp"].sum()), "inaudible_marks": int(x["n_inaudible"].sum())},
        "wer_as_registered": float(x["err"].sum() / n_ref),
        "wer_without_insertions": float((x["sub"].sum() + x["del"].sum()) / n_ref),
        "wer_inaudible_as_gap": float(gap_err / n_ref),
        "gap_split": {k: int(x[f"gap_{k}"].sum()) for k in ("sub", "del", "ins")},
        "insertion_share_top_5_clips": float(ins_sorted.head(5).sum() / max(ins_sorted.sum(), 1)),
        "insertion_share_top_10_clips": float(ins_sorted.head(10).sum() / max(ins_sorted.sum(), 1)),
        "clips_with_loop": int(x["loop"].sum()),
        "insertions_in_loop_clips": int(x.loc[x["loop"], "ins"].sum()),
        "wer_excluding_loop_clips": float(no_loop["err"].sum() / max(no_loop["n_ref"].sum(), 1)),
        "clips_hand_empty_model_not": int(((x["n_ref"] == 0) & (x["n_hyp"] > 0)).sum()),
        "median_clip_wer": float(x["clip_wer"].median()),
        "words_per_s_median": {"hand": float(x["ref_words_per_s"].median()),
                               "model": float(x["hyp_words_per_s"].median())},
        "keyword_misses": misses,
        "top_insertion_clips": x.sort_values("ins", ascending=False).head(TOP)[
            ["wid", "season", "duration_s", "n_ref", "n_inaudible", "n_hyp", "sub", "del", "ins",
             "gap_ins", "max_3gram_repeat"]].round(2).to_dict("records"),
    }
    (RESULTS / f"transcribe_accuracy_{model_name}_diagnosis.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "top_insertion_clips"}, indent=2))
    print(pd.DataFrame(out["top_insertion_clips"]).to_string(index=False))


if __name__ == "__main__":
    main()
