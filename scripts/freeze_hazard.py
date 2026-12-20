import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from rcl import hazard, lexicon, transcribe

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT / "results" / "hazard_dev.json"
ROWS = ROOT / "data" / "interim" / "hazard_rows.parquet"
THROUGHPUT = ROOT / "results" / "transcribe_throughput_medium.json"
OUT = ROOT / "results" / "hazard_frozen.json"
BLOCKS = ("2023", "2024", "2025", "2026a")
MEAN_TOL = 1e-6  # DERIVED: a logistic MLE with intercept reproduces the training event rate


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows_sha256(d):
    cols = ["session_key", "driver_number", "lap_number", "y"] + hazard.TRAFFIC + hazard.TEXT
    x = d[cols].sort_values(["session_key", "driver_number", "lap_number"]).reset_index(drop=True)
    return hashlib.sha256(x.to_csv(index=False).encode("utf-8")).hexdigest()


def main():
    if OUT.exists():
        sys.exit(f"STOP: {OUT.relative_to(ROOT)} exists; a frozen model is never rewritten")
    dev = json.loads(DEV.read_text())
    rep, prov = dev["report"], dev["provenance"]
    d = pd.read_parquet(ROWS)
    if rows_sha256(d) != prov["rows_sha256"]:
        sys.exit("STOP: training rows differ from those of the development run")
    if prov["lexicon_sha256"] != lexicon.spec_sha256():
        sys.exit("STOP: lexicon differs from the development run")
    ff = rep["full_fit"]
    knots = {k: np.asarray(v) for k, v in ff["knots"].items()}
    tr = d["block"].isin(BLOCKS).to_numpy()
    models = {}
    for m, extra in hazard.MODELS.items():
        beta = pd.Series(ff[m]["beta"], dtype=float)
        X = hazard.model_columns(d, knots, extra)
        if list(X.columns) != list(beta.index):
            sys.exit(f"STOP: design columns of {m} differ from the development fit")
        p = hazard.predict(beta, X[tr])
        gap = abs(p.mean() - d.loc[tr, "y"].mean())
        if gap > MEAN_TOL:
            sys.exit(f"STOP: frozen {m} does not reproduce the training event rate ({gap:.2e})")
        models[m] = {"columns": list(beta.index), "beta": beta.tolist(), "tau": ff[m]["tau"],
                     "converged": ff[m]["info"]["converged"], "separation_suspect": ff[m]["info"]["separation_suspect"]}
        print(f"  {m}: {len(beta)} columns, training mean p - y {gap:.1e}, tau {ff[m]['tau']:.5f}")
    threads = json.loads(THROUGHPUT.read_text())["report"]["chosen_cpu_threads"]
    frozen = {
        "models": models,
        "knots": ff["knots"],
        "phrase_set": rep["phrase_sets"]["sealed"],
        "train_event_rate": float(d.loc[tr, "y"].mean()),
        "train_rows": int(tr.sum()), "train_stops": int(d.loc[tr, "y"].sum()),
        "noise_floor_q95": rep["noise_floor"]["q95"],
        "development_bss_R_vs_B": rep["development"]["bss_R_vs_B"],
        "constants": {k: getattr(hazard, k) for k in ("TAIL_LAPS", "GAP_CAP_S", "GAP_CLIP_S", "SHRINK_LAPS",
                                                       "RATE_FLOOR", "TEXT_LAPS", "BASE_GAP", "PIT_LOSS_FIRST_S")},
        "transcriber": dict(transcribe.SETTINGS, model="medium", cpu_threads=threads),
        "provenance": {"rows_sha256": prov["rows_sha256"], "lexicon_sha256": prov["lexicon_sha256"],
                       "transcript_sha256": prov["transcript_sha256"],
                       "messages_lap_sha256": prov["messages_lap_sha256"],
                       "hazard_py_sha256": sha256_file(hazard.__file__),
                       "hazard_dev_json_sha256": sha256_file(DEV), "seed": prov["seed"]},
    }
    OUT.write_text(json.dumps(frozen, indent=2, default=float))
    print(f"wrote {OUT.relative_to(ROOT)}  SHA-256 {sha256_file(OUT)}")
    print("next: commit this file with scripts/evaluate_hazard.py; that commit's hash is the freeze hash")


if __name__ == "__main__":
    main()
