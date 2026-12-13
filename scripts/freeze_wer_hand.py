import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from rcl import wer

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "interim" / "wer_sample.parquet"
HAND = ROOT / "data" / "interim" / "wer_hand.csv"
FREEZE = ROOT / "results" / "wer_hand_freeze.json"
MIN_KEYWORDS = 30  # ASSUMED: smallest count for a usable recall estimate


def keyword_total(hand, wids):
    h = hand[hand["wid"].isin(wids) & ~hand["unintelligible"]]
    return int(sum(sum(wer.keyword_counts(wer.normalise(t)).values()) for t in h["text"]))


def main():
    if FREEZE.exists():
        raise FileExistsError(f"{FREEZE} exists; hand transcripts are frozen once")
    s = pd.read_parquet(SAMPLE)
    s = s[s["usable"]]
    hand = pd.read_csv(HAND, dtype={"text": str}, keep_default_na=False)
    hand["unintelligible"] = hand["unintelligible"].astype(str) == "True"
    main_ids = s.loc[s["set"] == "main", "wid"]
    res_ids = s.loc[s["set"] == "reserve", "wid"]

    missing = sorted(set(main_ids) - set(hand["wid"]))
    if missing:
        sys.exit(f"main set incomplete: {len(missing)} clips not saved, first {missing[:5]}")
    k_main = keyword_total(hand, main_ids)
    sets = ["main"]
    if k_main < MIN_KEYWORDS:
        missing_r = sorted(set(res_ids) - set(hand["wid"]))
        if missing_r:
            sys.exit(f"keyword occurrences in main set = {k_main} < {MIN_KEYWORDS}: transcribe the "
                     f"reserve set ({len(missing_r)} clips left), then run this again")
        sets.append("reserve")

    used = s.loc[s["set"].isin(sets), "wid"]
    out = {
        "sha256": hashlib.sha256(HAND.read_bytes()).hexdigest(),
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "sets": sets,
        "n_clips": int(len(used)),
        "n_unintelligible": int(hand.loc[hand["wid"].isin(used), "unintelligible"].sum()),
        "keyword_occurrences_main": k_main,
        "keyword_occurrences_used": keyword_total(hand, used),
    }
    FREEZE.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
