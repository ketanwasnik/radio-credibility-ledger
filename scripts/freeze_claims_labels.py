import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "interim" / "claims_sample.parquet"
LABELS = ROOT / "data" / "interim" / "claims_labels.csv"
FREEZE = ROOT / "results" / "claims_label_freeze.json"
CATS = ["PIT_NOW", "PIT_FUTURE", "STAY_OUT", "TYRE_NEG", "TYRE_POS", "ENERGY", "CODE"]
MIN_POSITIVES = 20  # ASSUMED: smallest count of true pit claims for a usable recall estimate


def positives(labels, lids):
    h = labels[labels["lid"].isin(lids) & ~labels["unintelligible"]]
    return {c: int(h[c].sum()) for c in ("PIT_NOW", "PIT_FUTURE")}


def main():
    if FREEZE.exists():
        sys.exit(f"STOP: {FREEZE} exists; labels are frozen once")
    s = pd.read_parquet(SAMPLE)
    s = s[s["usable"]]
    lab = pd.read_csv(LABELS, dtype={"speakers": str}, keep_default_na=False)
    for c in ["unintelligible"] + CATS:
        lab[c] = lab[c].astype(str) == "True"
    main_ids = s.loc[s["set"] == "main", "lid"]
    res_ids = s.loc[s["set"] == "reserve", "lid"]
    missing = sorted(set(main_ids) - set(lab["lid"]))
    if missing:
        sys.exit(f"main set incomplete: {len(missing)} clips not saved, first {missing[:5]}")
    k_main = positives(lab, main_ids)
    sets = ["main"]
    if min(k_main.values()) < MIN_POSITIVES:
        missing_r = sorted(set(res_ids) - set(lab["lid"]))
        if missing_r:
            sys.exit(f"true pit claims in main set {k_main}, below {MIN_POSITIVES}: label the reserve set "
                     f"({len(missing_r)} clips left), then run this again")
        sets.append("reserve")
    used = s.loc[s["set"].isin(sets), "lid"]
    u = lab[lab["lid"].isin(used)]
    out = {
        "sha256": hashlib.sha256(LABELS.read_bytes()).hexdigest(),
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "sets": sets,
        "n_clips": int(len(used)),
        "n_unintelligible": int(u["unintelligible"].sum()),
        "pit_positives_main": k_main,
        "pit_positives_used": positives(lab, used),
    }
    FREEZE.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
