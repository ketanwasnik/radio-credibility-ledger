import hashlib
import json
from pathlib import Path

import pandas as pd

from rcl import claims

ROOT = Path(__file__).resolve().parents[1]
SCORED = ROOT / "data" / "interim" / "claims_scored.parquet"
OUT = ROOT / "results" / "claims_score_pit_any.json"
SEED = 6211
N_BOOT = 2000
BRACKET = (0.82, 0.84)  # DERIVED: merged precision from the split census counts, one A2 clip undetermined


def main():
    d = pd.read_parquet(SCORED)
    d = d[~d["unintelligible"]].reset_index(drop=True)
    d["pred_PIT_ANY"] = d["pred_PIT_NOW"] | d["pred_PIT_FUTURE"]
    d["true_PIT_ANY"] = d["true_PIT_NOW"] | d["true_PIT_FUTURE"]
    p, r = claims.precision_recall(d, "PIT_ANY", key="key")
    (plo, phi), (rlo, rhi) = claims.bootstrap_pr(d, "PIT_ANY", N_BOOT, SEED, key="key")
    fp = d.loc[d["pred_PIT_ANY"] & ~d["true_PIT_ANY"], ["lid", "key"]]
    fn = d.loc[~d["pred_PIT_ANY"] & d["true_PIT_ANY"], ["lid", "key"]]
    ok = BRACKET[0] <= p <= BRACKET[1]
    out = {
        "precision": p, "precision_ci90": [plo, phi], "recall": r, "recall_ci90": [rlo, rhi],
        "weighted": claims.weighted_confusion(d, "PIT_ANY", key="key"),
        "false_hits": fp.to_dict("records"), "missed": fn.to_dict("records"),
        "check_Q1": {"bracket": list(BRACKET), "value": p, "pass": ok},
        "scored_file_sha256": hashlib.sha256(SCORED.read_bytes()).hexdigest(), "seed": SEED, "n_boot": N_BOOT,
    }
    OUT.write_text(json.dumps(out, indent=2))
    print(f"PIT_ANY precision {p:.3f} [{plo:.3f}, {phi:.3f}]  recall {r:.3f} [{rlo:.3f}, {rhi:.3f}]")
    print(f"false hits ({len(fp)}): {' '.join(fp['lid'])}")
    print(f"missed ({len(fn)}): {' '.join(fn['lid'])}")
    print(f"Q1 merged pit-claim precision {p:.3f}  {BRACKET}  {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()
