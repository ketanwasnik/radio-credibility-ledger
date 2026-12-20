import re

import numpy as np
import pandas as pd

import run_claim_outcomes as r
from rcl import align, outcomes


def collapse(s):
    return re.sub(r"\d+", "#", str(s))


def main():
    msgs, data, _ = r.load()
    rc = data["race_control"]
    windows = align.lap_windows(data["laps"])
    pit_tab = align.pit_table(data["pit"])
    end = windows.groupby("session_key")["t_end"].max().to_dict()
    periods = outcomes.status_periods(rc, end)

    print("A. SafetyCar-category messages (numbers collapsed):")
    print(rc.loc[rc["category"] == "SafetyCar", "message"].map(collapse).value_counts().to_string())
    print("\nB. Flag-category messages, top 25 (numbers collapsed):")
    print(rc.loc[rc["category"] == "Flag", "message"].map(collapse).value_counts().head(25).to_string())
    print("\nC. flag column values:", rc["flag"].value_counts(dropna=False).to_dict() if "flag" in rc else "none")

    periods["minutes"] = (periods["t1"] - periods["t0"]).dt.total_seconds() / 60
    print("\nD. periods by kind:")
    print(periods.groupby("kind").agg(n=("kind", "size"), closed=("closed", "sum"),
                                      median_min=("minutes", "median"), max_min=("minutes", "max")).to_string())
    t = rc.assign(t=outcomes.ingest.to_utc(rc["date"]))
    print("\nE. unclosed SC/VSC periods: next SafetyCar/Flag(track) messages within 20 min (collapsed):")
    for _, p in periods[~periods["closed"] & periods["kind"].isin(["SC", "VSC"])].iterrows():
        nxt = t[(t["session_key"] == p["session_key"]) & (t["t"] > p["t0"]) &
                (t["t"] <= p["t0"] + pd.Timedelta(minutes=20)) & t["category"].isin(["SafetyCar", "Flag"])]
        nxt = nxt[~nxt["message"].fillna("").str.contains(r"\bCAR \d+|SECTOR", regex=True)]
        print(f"  {p['session_key']} {p['kind']}: " + " | ".join(nxt["message"].map(collapse).head(6)))

    st_any = outcomes.lap_status(windows, periods)
    st_whole = outcomes.lap_status(windows, periods, whole_lap=True)
    tab = outcomes.stops(pit_tab, data["stints"], periods)
    print("\nF. lap-time ratio, any-overlap vs whole-lap rule (median, n laps):")
    for name, st in (("any-overlap", st_any), ("whole-lap", st_whole)):
        chk, _, ratios = r.checks_data(st, tab, periods, data["weather"], pit_tab)
        print(f"  {name}: SC {chk['R1']:.3f} (n {len(ratios['SC'])}), VSC {chk['R2']:.3f} (n {len(ratios['VSC'])})")

    print("\nG. red-flag periods:")
    for _, p in periods[periods["kind"] == "RED"].iterrows():
        pt = pit_tab[pit_tab["session_key"] == p["session_key"]]
        over = pt[(pt["t_entry"] < p["t1"]) & (pt["t_pit"] > p["t0"])]
        n_drv = windows[windows["session_key"] == p["session_key"]]["driver_number"].nunique()
        after = windows[(windows["session_key"] == p["session_key"]) & (windows["t_start"] > p["t1"])]
        print(f"  {p['session_key']}: {p['minutes']:.0f} min, closed {p['closed']}, drivers {n_drv}, "
              f"pit records overlapping {over['driver_number'].nunique()}, of them lane>=600 s "
              f"{over.loc[over['lane_duration'] >= r.RED_LANE_S, 'driver_number'].nunique()}, "
              f"median lane {over['lane_duration'].median() if len(over) else np.nan:.0f} s, laps after restart {len(after)}")

    print("\nH. pit records with no new stint, outside red and SC:")
    other = tab[~tab["new_stint"] & ~tab["under_red"]].copy()
    last = windows.groupby(["session_key", "driver_number"])["lap_number"].max()
    other["last_lap"] = other.set_index(["session_key", "driver_number"]).index.map(last).to_numpy()
    other["retired_after"] = other["pit_lap"] >= other["last_lap"] - 1
    print(f"  total {len(other)}; car's last or second-last lap (retirement in pits) {int(other['retired_after'].sum())}; "
          f"lane time median {other.loc[~other['retired_after'], 'lane_duration'].median():.1f} s for the rest "
          f"vs {tab.loc[tab['is_stop'], 'lane_duration'].median():.1f} s for stops")
    s = data["stints"]
    print(f"  stints rows {len(s)}; sessions with stints {s['session_key'].nunique()} of {windows['session_key'].nunique()}")


if __name__ == "__main__":
    main()
