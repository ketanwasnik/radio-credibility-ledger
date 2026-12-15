import json
import platform
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rcl import audio, batch, lexicon

ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data" / "interim"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
TRANSCRIPTS = INTERIM / "transcripts_medium.parquet"
MESSAGES = INTERIM / "messages_lap.parquet"
OUT = INTERIM / "claims_lexicon.parquet"

TRANSCRIPT_SHA256 = "af2df60aeb719aa8b3de7af5906d3470637c3833e957c81e8f36e5f713f03997"
MESSAGES_SHA256 = "d658b48acc3f468cc16c61cdb76b739d88ae7a51f9aba55fe52d5b2e6f85dbbb"
TRANSCRIPT_HASH_COLS = ["source_id", "ok", "text", "n_tokens"]
MESSAGES_HASH_COLS = ["source_id", "lap", "is_call", "is_box"]
CLAIM_COLS = list(lexicon.CATEGORIES)
CLAIMS_HASH_COLS = ["source_id"] + CLAIM_COLS
SEASON_TAG = "2018-2021, 2023-2025 history, R26 rounds 1-12"
SAMPLE_TAG = "broadcast radio sample"

BRACKETS = {
    "X1": (35, 70), "X2": (15, 70), "X3": (45, 100), "X4": (0.02, 0.08), "X5": (2.0, None), "X6": (0.95, None),
}
LABELS = {
    "X1": "PIT_NOW clips in the message pool",
    "X2": "PIT_FUTURE clips in the message pool",
    "X3": "STAY_OUT clips in the message pool",
    "X4": "TYRE_NEG share of the message pool",
    "X5": "ENERGY share 2026 / ENERGY share 2023-2025",
    "X6": "Share of immediate box calls (alignment flag) marked PIT_NOW",
}


def within(cid, v):
    lo, hi = BRACKETS[cid]
    return v is not None and np.isfinite(v) and (lo is None or v >= lo) and (hi is None or v <= hi)


def plot_engineering(share, n, path):
    fig, ax = plt.subplots(figsize=(11, 4.8))
    cats = CLAIM_COLS
    seasons = list(share.index)
    x = np.arange(len(seasons))
    wbar = 0.8 / len(cats)
    for k, c in enumerate(cats):
        ax.bar(x + (k - len(cats) / 2 + 0.5) * wbar, 100 * share[c].to_numpy(), wbar, label=c)
    ax.set_xticks(x, [f"{s}{' R1-12' if s == 2026 else ''}\nn={n[s]}" for s in seasons], fontsize=8)
    ax.set_ylabel("Clips with the category (% of clips)")
    split = sum(s < 2023 for s in seasons) - 0.5
    top = ax.get_ylim()[1] * 1.08
    ax.set_ylim(0, top)
    ax.axvline(split, color="0.5", lw=0.8, ls="--")
    ax.text(split - 0.1, top * 0.97, "all clips (no session timing)", ha="right", va="top", fontsize=8, color="0.3")
    ax.text(split + 0.1, top * 0.97, "in-window clips", ha="left", va="top", fontsize=8, color="0.3")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    ax.set_title(f"Claim categories per season, lexicon {lexicon.VERSION} on frozen medium transcripts\n"
                 f"measured · {SEASON_TAG} · {SAMPLE_TAG}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    t = pd.read_parquet(TRANSCRIPTS)
    h = batch.table_sha256(t, TRANSCRIPT_HASH_COLS)
    if h != TRANSCRIPT_SHA256:
        sys.exit(f"STOP: transcript hash {h} differs from the reference")
    msgs = pd.read_parquet(MESSAGES)
    hm = batch.table_sha256(msgs, MESSAGES_HASH_COLS)
    if hm != MESSAGES_SHA256:
        sys.exit(f"STOP: message-lap hash {hm} differs from the reference")
    t = t[t["ok"].astype(bool)].reset_index(drop=True)
    audio.assert_sealed(t)

    f = lexicon.flags(lexicon.normalised(t["text"]))
    claims = pd.concat([t[["source_id", "source", "season", "round", "session_key", "driver_number", "team",
                           "in_window"]], f], axis=1)
    claims.to_parquet(OUT, index=False)
    ch = batch.table_sha256(claims, CLAIMS_HASH_COLS)

    pool = msgs[["source_id", "season", "is_call"]].merge(claims[["source_id"] + CLAIM_COLS], on="source_id",
                                                          how="left", validate="one_to_one")
    if pool[CLAIM_COLS].isna().any().any():
        sys.exit("STOP: message pool rows without a transcript")
    hist = pool["season"] <= 2025
    e_hist = float(pool.loc[hist, "ENERGY"].mean())
    e_26 = float(pool.loc[~hist, "ENERGY"].mean())
    calls = pool[pool["is_call"].astype(bool)]
    values = {
        "X1": int(pool["PIT_NOW"].sum()), "X2": int(pool["PIT_FUTURE"].sum()), "X3": int(pool["STAY_OUT"].sum()),
        "X4": float(pool["TYRE_NEG"].mean()), "X5": e_26 / e_hist if e_hist > 0 else float("nan"),
        "X6": float(calls["PIT_NOW"].mean()) if len(calls) else float("nan"),
    }
    checks = [{"id": k, "check": LABELS[k], "value": v, "bracket": BRACKETS[k], "pass": within(k, v)}
              for k, v in values.items()]

    early = claims[claims["season"] < 2023]
    late = claims[(claims["season"] >= 2023) & claims["in_window"].astype(bool)]
    per = pd.concat([early, late])
    share = per.groupby("season")[CLAIM_COLS].mean().sort_index()
    n = per.groupby("season").size().to_dict()
    pool_counts = {str(s): {c: int(g[c].sum()) for c in CLAIM_COLS} | {"n": int(len(g))}
                   for s, g in pool.groupby("season")}

    out = {
        "checks": checks,
        "report": {
            "claims_sha256": ch, "lexicon_sha256": lexicon.spec_sha256(), "lexicon_version": lexicon.VERSION,
            "n_clips": int(len(claims)), "n_pool": int(len(pool)), "pool_counts_by_season": pool_counts,
            "share_by_season": {str(s): {c: float(share.loc[s, c]) for c in CLAIM_COLS} for s in share.index},
            "energy_share_2023_2025": e_hist, "energy_share_2026": e_26, "n_immediate_calls": int(len(calls)),
        },
        "provenance": {
            "transcript_sha256": h, "messages_lap_sha256": hm, "python_version": platform.python_version(),
            "pandas_version": pd.__version__, "transcriber": "faster-whisper medium, frozen settings",
            "season_tag": SEASON_TAG, "sample_tag": SAMPLE_TAG,
        },
    }
    (RESULTS / "claims_extract.json").write_text(json.dumps(out, indent=2, default=str))
    plot_engineering(share, n, FIGURES / "claims_category_share_by_season.png")

    for c in checks:
        print(f"{c['id']:3s} {c['value']!s:>22.22s}  {c['bracket']}  {'PASS' if c['pass'] else 'FAIL'}")
    print(f"claims table hash {ch}")
    print(f"lexicon {lexicon.VERSION} hash {lexicon.spec_sha256()}")
    print(f"pool counts by season {json.dumps(pool_counts)}")


if __name__ == "__main__":
    main()
