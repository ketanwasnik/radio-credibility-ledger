import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rcl import coverage, ingest

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "cache" / "openf1"
INTERIM = ROOT / "data" / "interim"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

OPENF1_YEARS = (2023, 2024, 2025, 2026)
HIST_YEARS = (2023, 2024, 2025)
GATE_YEAR = 2026
MAX_ROUND = {GATE_YEAR: 12}
DUP_TOL_S = 5.0  # ASSUMED
WINDOW_PRE = pd.Timedelta(minutes=15)  # ASSUMED
WINDOW_POST = pd.Timedelta(minutes=30)  # ASSUMED
GATE_RATIO = 0.25  # ASSUMED
GATE_RATIO_SENS = (0.15, 0.50)
SEASON_TAG = "2018-2025 history, R26 rounds 1-12"
SAMPLE_TAG = "broadcast radio sample"

BRACKETS = {
    "S1": (50, 150),
    "S2": (0.80, None),
    "S3": (0, 0),
    "S4": (0, 0),
    "S5": (0.95, None),
}


def within(cid, value):
    lo, hi = BRACKETS[cid]
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return False
    return (lo is None or value >= lo) and (hi is None or value <= hi)


def plot_counts(hf_counts, sess, path):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.scatter(pd.to_datetime(hf_counts["session_date"]), hf_counts["n"], s=12,
               color="#4C72B0", label="Hugging Face (2018-2025)")
    ax.scatter(sess["date_start"].dt.tz_localize(None), sess["n_openf1"], s=12, marker="x",
               color="#C44E52", label=f"OpenF1 (2023-2025, {GATE_YEAR} rounds 1-{MAX_ROUND[GATE_YEAR]})")
    g = sess[sess["season"] == GATE_YEAR]
    if len(g):
        ax.axvspan(g["date_start"].min().tz_localize(None), g["date_start"].max().tz_localize(None),
                   color="0.9", zorder=0, label=f"{GATE_YEAR} rounds 1-{MAX_ROUND[GATE_YEAR]}")
    ax.set_xlabel("Race date")
    ax.set_ylabel("Clips per race (count)")
    ax.set_title(f"Broadcast radio clips per race by source\nmeasured · {SEASON_TAG} · {SAMPLE_TAG}",
                 fontsize=10)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_heatmap(table, path):
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(table) + 1.6))
    im = ax.imshow(table.values, aspect="auto", cmap="Blues")
    ax.set_xticks(range(table.shape[1]), [str(c) for c in table.columns])
    ax.set_yticks(range(table.shape[0]), table.index)
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            ax.text(j, i, str(int(table.values[i, j])), ha="center", va="center", fontsize=7)
    ax.set_xlabel(f"{GATE_YEAR} round")
    ax.set_title(f"De-duplicated clips in session window per team, {GATE_YEAR} rounds "
                 f"1-{MAX_ROUND[GATE_YEAR]}\nmeasured · R26 · {SAMPLE_TAG}", fontsize=10)
    fig.colorbar(im, ax=ax, label="Clips (count)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    for d in (CACHE, INTERIM, RESULTS, FIGURES):
        d.mkdir(parents=True, exist_ok=True)

    revision = ingest.hf_revision()
    hf = coverage.hf_all_clips(ingest.hf_metadata(revision))
    sessions = coverage.race_sessions(OPENF1_YEARS, CACHE, MAX_ROUND)
    of, keys = coverage.openf1_race_clips(sessions, CACHE)
    openf1_query_utc = datetime.now(timezone.utc).isoformat()

    races = coverage.match_hf_races(hf, sessions)
    hf = hf.merge(races[["race_id", "session_key"]], on="race_id", how="left")
    clips = pd.concat([hf, of], ignore_index=True)
    clips["session_key"] = clips["session_key"].astype("Int64")
    clips = clips.merge(sessions[["session_key", "season", "round", "date_start", "date_end"]]
                        .rename(columns={"season": "season_s"}), on="session_key", how="left")
    clips["season"] = clips["season"].fillna(clips["season_s"]).astype(int)
    clips["timed"] = clips["session_key"].notna()
    clips["in_window"] = (clips["timed"]
                          & (clips["t_msg_utc"] >= clips["date_start"] - WINDOW_PRE)
                          & (clips["t_msg_utc"] <= clips["date_end"] + WINDOW_POST))
    clips = clips.merge(keys, on=["session_key", "driver_number"], how="left")

    pairs = coverage.overlap_pairs(clips[clips["source"] == "hf"], clips[clips["source"] == "openf1"])
    clips = ingest.mark_duplicates(clips, pairs, DUP_TOL_S)
    sess = coverage.per_session_counts(sessions, clips)

    timed = clips[clips["timed"]]
    hf_counts = (hf.groupby("race_id").agg(n=("source_id", "size"), session_date=("session_date", "first"))
                 .reset_index())
    hist_races = races[races["season"].isin(HIST_YEARS)]
    m_hist = float(sess.loc[sess["season"].isin(HIST_YEARS), "n_openf1_window"].median())
    m_gate = float(sess.loc[sess["season"] == GATE_YEAR, "n_openf1_window"].median())
    ratio = m_gate / m_hist if m_hist > 0 else float("nan")

    values = {
        "S1": float(hf_counts["n"].median()),
        "S2": float((pairs["dt_s"].abs() <= DUP_TOL_S).mean()) if len(pairs) else float("nan"),
        "S3": int((hist_races["n_candidates"] != 1).sum()),
        "S4": int(timed["team"].isna().sum()),
        "S5": float(timed["in_window"].mean()) if len(timed) else float("nan"),
    }
    checks = [{"id": c, "value": v, "bracket": BRACKETS[c], "pass": bool(within(c, v))}
              for c, v in values.items()]
    gate = {
        "m_hist": m_hist,
        "m_2026_rounds_1_12": m_gate,
        "ratio": ratio,
        "threshold": GATE_RATIO,
        "pass": bool(ratio >= GATE_RATIO),
        "pass_at_sensitivity": {str(t): bool(ratio >= t) for t in GATE_RATIO_SENS},
    }

    out_window = timed[~timed["in_window"]]
    rel_min = np.where(out_window["t_msg_utc"] < out_window["date_start"],
                       (out_window["t_msg_utc"] - out_window["date_start"]).dt.total_seconds() / 60.0,
                       (out_window["t_msg_utc"] - out_window["date_end"]).dt.total_seconds() / 60.0)
    g26 = sess[sess["season"] == GATE_YEAR]
    report = {
        "n_hf_races": int(hf_counts.shape[0]),
        "n_openf1_sessions": int(sess.shape[0]),
        "median_hf_clips_per_race_by_season": hf_counts.assign(season=hf_counts["race_id"].str[:4])
        .groupby("season")["n"].median().to_dict(),
        "median_openf1_window_clips_per_race_by_season": sess.groupby("season")["n_openf1_window"]
        .median().to_dict(),
        "median_teams_heard_per_race_by_season": sess.groupby("season")["n_teams_kept"].median().to_dict(),
        "gate_year_rounds_with_zero_clips": int((g26["n_openf1_window"] == 0).sum()),
        "hf_races_2023_2025_by_candidates": hist_races["n_candidates"].value_counts().to_dict(),
        "outside_window_minutes_before_start_or_after_end": {
            "n": int(len(out_window)),
            "quantiles": dict(zip(["min", "q25", "median", "q75", "max"],
                                  np.quantile(rel_min, [0, 0.25, 0.5, 0.75, 1]).tolist()))
            if len(out_window) else {},
        },
    }
    provenance = {
        "hf_dataset": ingest.HF_REPO,
        "hf_revision": revision,
        "openf1_base": ingest.OPENF1_BASE,
        "openf1_query_utc": openf1_query_utc,
        "openf1_cache": "data/cache/openf1",
        "python_version": platform.python_version(),
        "pandas_version": pd.__version__,
        "season_tag": SEASON_TAG,
        "sample": SAMPLE_TAG,
    }

    heat = (clips[clips["timed"] & (clips["season"] == GATE_YEAR) & clips["in_window"]
                  & clips["dup_of"].isna() & clips["team"].notna()]
            .pivot_table(index="team", columns="round", values="source_id", aggfunc="size", fill_value=0))
    teams_2026 = keys[keys["session_key"].isin(g26["session_key"])]["team"].dropna().unique()
    heat = heat.reindex(index=sorted(teams_2026), columns=range(1, MAX_ROUND[GATE_YEAR] + 1),
                        fill_value=0).fillna(0).astype(int)

    if (sess[["n_hf", "n_openf1", "n_openf1_window"]] < 0).any().any():
        raise ValueError("negative clip counts")

    clips.drop(columns=["season_s"]).to_parquet(INTERIM / "clips_all.parquet", index=False)
    sess.drop(columns=["date_end"]).to_csv(RESULTS / "ingest_coverage_per_session.csv", index=False)
    (RESULTS / "ingest_coverage.json").write_text(json.dumps(
        {"checks": checks, "gate": gate, "report": report, "provenance": provenance},
        indent=2, default=str))
    plot_counts(hf_counts, sess, FIGURES / "ingest_coverage_clips_per_race.png")
    if heat.size:
        plot_heatmap(heat, FIGURES / "ingest_coverage_2026_team_round.png")

    for c in checks:
        print(f"{c['id']:<3} {'PASS' if c['pass'] else 'FAIL'}  value={c['value']}  bracket={c['bracket']}")
    print(f"G1  {'PASS' if gate['pass'] else 'FAIL'}  m_hist={m_hist}  m_{GATE_YEAR}={m_gate}  "
          f"ratio={ratio:.3f}  threshold={GATE_RATIO}")
    print("ALL CHECKS PASS:", all(c["pass"] for c in checks))


if __name__ == "__main__":
    main()
