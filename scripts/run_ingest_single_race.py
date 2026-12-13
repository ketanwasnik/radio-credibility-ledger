import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rcl import ingest

ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data" / "interim"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

SEASON = 2025
EVENT = "Abu Dhabi"
HF_RACE_ID = "2025_Abu_Dhabi_Grand_Prix"
DUP_TOL_S = 5.0  # ASSUMED
DUP_TOL_SENS_S = (2.0, 10.0)
WINDOW_PRE = pd.Timedelta(minutes=15)  # ASSUMED
WINDOW_POST = pd.Timedelta(minutes=30)  # ASSUMED
WINDOW_SENS = (pd.Timedelta(0), pd.Timedelta(minutes=60))
MIN_LAP1_DRIVERS = 10  # ASSUMED
N_TOP_TEAMS = 4
PLOT_RANGE_S = 30.0
SEASON_TAG = "2025 history"
SAMPLE_TAG = "broadcast radio sample"

BRACKETS = {
    "C1": (50, 150),
    "C2": (50, 150),
    "C3": (0.80, 1.25),
    "C4a": (0.80, None),
    "C4b": (None, 1.0),
    "C5": (0, 0),
    "C6": (0.95, None),
    "C7": (-5.0, 10.0),
    "C8a": (10, 10),
    "C8b": (0.40, None),
}
STRICT_LOWER = {"C8b"}


def within(cid, value):
    lo, hi = BRACKETS[cid]
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return False
    if lo is not None and (value <= lo if cid in STRICT_LOWER else value < lo):
        return False
    return hi is None or value <= hi


def share_within(dt, tol):
    return float((dt.abs() <= tol).mean()) if len(dt) else float("nan")


def plot_offsets(dt, path):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(dt.dropna().clip(-PLOT_RANGE_S, PLOT_RANGE_S),
            bins=np.arange(-PLOT_RANGE_S, PLOT_RANGE_S + 1.0, 1.0), color="#4C72B0")
    for x in (-DUP_TOL_S, DUP_TOL_S):
        ax.axvline(x, color="k", ls="--", lw=1)
    ax.set_xlabel(f"Offset to nearest OpenF1 clip, same driver (s), clipped to ±{PLOT_RANGE_S:.0f} s")
    ax.set_ylabel("Hugging Face clips (count)")
    ax.set_title(f"{SEASON} {EVENT} GP race: source timestamp agreement\n"
                 f"measured · {SEASON_TAG} · {SAMPLE_TAG}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_teams(counts, top, path):
    fig, ax = plt.subplots(figsize=(7, 4))
    colours = ["#C44E52" if t in top else "#8C8C8C" for t in counts.index]
    ax.barh(counts.index, counts.values, color=colours)
    ax.invert_yaxis()
    ax.set_xlabel("De-duplicated clips in session window (count)")
    ax.set_title(f"{SEASON} {EVENT} GP race: clips per team (red: {N_TOP_TEAMS} best-classified teams)\n"
                 f"measured · {SEASON_TAG} · {SAMPLE_TAG}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    for d in (INTERIM, RESULTS, FIGURES):
        d.mkdir(parents=True, exist_ok=True)

    revision = ingest.hf_revision()
    meta = ingest.hf_metadata(revision)
    hf = ingest.hf_race_clips(meta, HF_RACE_ID)
    dates = meta.loc[meta["race_id"] == HF_RACE_ID, "session_date"].unique()
    if len(dates) != 1:
        raise ValueError(f"{len(dates)} session dates for {HF_RACE_ID}")

    of_sess = ingest.pick_session(ingest.openf1_race_sessions(SEASON), dates[0])
    key = int(of_sess["session_key"])
    radio = ingest.openf1_get("team_radio", session_key=key)
    drivers = ingest.openf1_get("drivers", session_key=key)
    result = ingest.openf1_get("session_result", session_key=key)
    laps1 = ingest.openf1_get("laps", session_key=key, lap_number=1)
    openf1_query_utc = datetime.now(timezone.utc).isoformat()

    of = ingest.openf1_clips(radio)
    clips = pd.concat([hf, of], ignore_index=True).assign(
        season=SEASON, round=int(of_sess["round"]), session="R")
    clips = ingest.flag_window(clips, of_sess["date_start"], of_sess["date_end"], WINDOW_PRE, WINDOW_POST)
    clips = ingest.attach_drivers(clips, drivers)
    pairs = ingest.nearest_partner(hf, of)
    clips = ingest.mark_duplicates(clips, pairs, DUP_TOL_S)

    n_hf, n_of = len(hf), len(of)
    matched = pairs.loc[pairs["dt_s"].abs() <= DUP_TOL_S, "dt_s"]
    win_share = clips.groupby("source")["in_window"].mean()
    kept = clips[clips["dup_of"].isna() & clips["in_window"] & clips["team"].notna()]
    top = ingest.best_classified_teams(result, drivers, N_TOP_TEAMS)
    team_counts = kept["team"].value_counts()
    lap1_med, lap1_n = ingest.lap1_offset_min(laps1, of_sess["date_start"])

    values = {
        "C1": n_hf,
        "C2": n_of,
        "C3": n_hf / n_of if n_of else float("nan"),
        "C4a": share_within(pairs["dt_s"], DUP_TOL_S),
        "C4b": float(matched.abs().median()) if len(matched) else float("nan"),
        "C5": int(clips["driver_code"].isna().sum()),
        "C6": float(win_share.min()) if len(win_share) else float("nan"),
        "C7": lap1_med,
        "C8a": int(kept["team"].nunique()),
        "C8b": float(kept["team"].isin(top).mean()) if len(kept) else float("nan"),
    }
    checks = []
    for c, v in values.items():
        ok = within(c, v)
        if c == "C7":
            ok = ok and lap1_n >= MIN_LAP1_DRIVERS
        checks.append({"id": c, "value": v, "bracket": BRACKETS[c], "pass": bool(ok)})

    sensitivity = {
        "C4a_by_tolerance_s": {str(t): share_within(pairs["dt_s"], t) for t in DUP_TOL_SENS_S},
        "C6_by_source": win_share.to_dict(),
        "C6_by_source_window_pre0_post60": ingest.flag_window(
            clips, of_sess["date_start"], of_sess["date_end"], *WINDOW_SENS
        ).groupby("source")["in_window"].mean().to_dict(),
        "C7_drivers_with_lap1_date": lap1_n,
        "best_classified_teams": top,
    }
    provenance = {
        "hf_dataset": ingest.HF_REPO,
        "hf_revision": revision,
        "openf1_base": ingest.OPENF1_BASE,
        "openf1_query_utc": openf1_query_utc,
        "openf1_session_key": key,
        "round_derived": int(of_sess["round"]),
        "python_version": platform.python_version(),
        "season_tag": SEASON_TAG,
        "sample": SAMPLE_TAG,
    }

    clips.to_parquet(INTERIM / "clips_2025_abu_dhabi.parquet", index=False)
    (RESULTS / "ingest_single_race.json").write_text(json.dumps(
        {"checks": checks, "sensitivity": sensitivity, "provenance": provenance},
        indent=2, default=str))

    if pairs["dt_s"].notna().any():
        plot_offsets(pairs["dt_s"], FIGURES / "ingest_single_race_offsets.png")
    if len(team_counts):
        plot_teams(team_counts, top, FIGURES / "ingest_single_race_teams.png")

    for c in checks:
        print(f"{c['id']:<4} {'PASS' if c['pass'] else 'FAIL'}  value={c['value']}  bracket={c['bracket']}")
    print("ALL PASS:", all(c["pass"] for c in checks))


if __name__ == "__main__":
    main()
