import numpy as np
import pandas as pd

from rcl import align, coverage

T0 = pd.Timestamp("2025-06-01T13:03:30Z")
LAP_S = 90.0


def _laps(session=9001, driver=4, n=10, pit_out=(6,)):
    return pd.DataFrame({
        "session_key": session, "driver_number": driver, "lap_number": range(1, n + 1),
        "date_start": [(T0 + pd.Timedelta(seconds=LAP_S * i)).isoformat() for i in range(n)],
        "lap_duration": LAP_S, "is_pit_out_lap": [i + 1 in pit_out for i in range(n)],
    })


def _pit(session=9001, driver=4, lap=5, into_lap_s=80.0):
    t = T0 + pd.Timedelta(seconds=LAP_S * (lap - 1) + into_lap_s)
    return pd.DataFrame({"session_key": [session], "driver_number": [driver], "lap_number": [lap],
                         "date": [t.isoformat()], "lane_duration": [21.0]})


def _msgs(seconds, session=9001, driver="4", season=2025):
    return pd.DataFrame({
        "source_id": [f"c{i}" for i in range(len(seconds))],
        "session_key": pd.array([session] * len(seconds), dtype="Int64"),
        "driver_number": driver, "season": season,
        "t_msg_utc": [T0 + pd.Timedelta(seconds=s) for s in seconds],
    }).assign(t_msg_utc=lambda d: d["t_msg_utc"].dt.as_unit("us"))


def _lapped(seconds, **kw):
    return align.assign_laps(_msgs(seconds, **kw), align.lap_windows(_laps())).set_index("source_id")


def test_lap_assignment_inside_before_and_after():
    m = _lapped([LAP_S * 4 + 10, -60, LAP_S * 10 + 5, 0.0])
    assert m.loc["c0", "lap"] == 5 and m.loc["c3", "lap"] == 1
    assert pd.isna(m.loc["c1", "lap"]) and pd.isna(m.loc["c2", "lap"])


def test_post_race_message_not_given_last_lap():
    m = _lapped([LAP_S * 10 + 600])
    assert pd.isna(m.loc["c0", "lap"])


def test_missing_lap_start_uses_own_duration():
    laps = _laps()
    laps.loc[laps["lap_number"] == 6, "date_start"] = None
    w = align.lap_windows(laps).set_index("lap_number")
    assert w.loc[5, "t_end"] == w.loc[5, "t_start"] + pd.Timedelta(seconds=LAP_S)
    m = align.assign_laps(_msgs([LAP_S * 5 + 30]), align.lap_windows(laps))
    assert pd.isna(m.loc[0, "lap"])


def test_other_session_gets_no_lap():
    m = _lapped([LAP_S * 4 + 10], session=9002)
    assert pd.isna(m.loc["c0", "lap"])


def test_gate_counts_within_one_lap_and_no_pit_as_outside():
    m = align.assign_laps(_msgs([LAP_S * 3 + 40, LAP_S * 4 + 50, LAP_S * 1 + 5]),
                          align.lap_windows(_laps()))
    other = align.assign_laps(_msgs([LAP_S * 4 + 50], driver="16").assign(source_id="x"),
                              align.lap_windows(_laps(driver=16)))
    near = align.nearest_pit(pd.concat([m, other], ignore_index=True), align.pit_table(_pit()))
    assert align.within_share(near, 1) == (2, 4)


def test_forward_lag_sign_and_value():
    m = align.assign_laps(_msgs([LAP_S * 4 + 50]), align.lap_windows(_laps()))
    f = align.forward_lag(m, align.pit_table(_pit(into_lap_s=80.0)), 3)
    assert f.loc[0, "dlap"] == 0 and abs(f.loc[0, "lag_s"] - 30.0) < 1e-6


def test_injected_two_lap_delay_fails_gate():
    calls = [LAP_S * (lap - 1) + 60 for lap in (5, 5, 5, 4, 5)]
    pits = align.pit_table(_pit())
    w = align.lap_windows(_laps())
    ok = align.within_share(align.nearest_pit(align.assign_laps(_msgs(calls), w), pits), 1)
    late = align.within_share(align.nearest_pit(
        align.assign_laps(_msgs([c + 2 * LAP_S for c in calls]), w), pits), 1)
    assert ok[0] / ok[1] == 1.0 and late[0] / late[1] < 0.8


def test_pit_semantics_detects_off_by_one_lap():
    w = align.lap_windows(_laps())
    good = align.pit_semantics(align.pit_table(_pit(lap=5)), w)
    assert good["out_lap_flag"].all() and good["date_in_lap"].all()
    bad = align.pit_table(_pit(lap=5)).assign(pit_lap=lambda d: d["pit_lap"] + 1)
    assert not align.pit_semantics(bad, w)["out_lap_flag"].any()


def test_pit_in_other_session_not_matched():
    m = align.assign_laps(_msgs([LAP_S * 4 + 50]), align.lap_windows(_laps()))
    near = align.nearest_pit(m, align.pit_table(_pit(session=9002)))
    assert pd.isna(near.loc[0, "dlap"])


def test_text_flags():
    df = pd.DataFrame({"text": ["Box, box.", "Don't box, stay out", "Box this lap", "We're boxing",
                                "Box-box, confirm", None, "boxer"]})
    f = align.text_flags(df)
    assert list(f["is_call"]) == [True, False, True, False, True, False, False]
    assert list(f["is_box"]) == [True, True, True, True, True, False, False]


def test_open_sessions_never_list_sealed_rounds(tmp_path, monkeypatch):
    def payload(cache, endpoint, **p):
        n = 20
        return pd.DataFrame({
            "session_key": [p["year"] * 100 + i for i in range(1, n + 1)],
            "date_start": [(pd.Timestamp(f"{p['year']}-03-01T05:00:00Z") + pd.Timedelta(days=14 * i))
                           .isoformat() for i in range(n)],
            "date_end": [(pd.Timestamp(f"{p['year']}-03-01T07:00:00Z") + pd.Timedelta(days=14 * i))
                         .isoformat() for i in range(n)],
            "is_cancelled": False,
        })
    monkeypatch.setattr(coverage, "cached_get", payload)
    s = align.open_sessions(tmp_path)
    assert s.loc[s["season"] == 2026, "round"].max() == 12
    assert s.loc[s["season"] == 2025, "round"].max() == 20


def test_cluster_bootstrap_median_diff():
    rng = np.random.default_rng(1)
    v = rng.normal(20, 5, 400)
    g = np.repeat(["a", "b"], 200)
    c = np.tile(np.repeat(np.arange(20), 10), 2)
    p, lo, hi = align.cluster_bootstrap_median_diff(v, g, c, "a", "b", 500, 3)
    assert lo < 0 < hi
    p, lo, hi = align.cluster_bootstrap_median_diff(v + np.where(g == "b", 30, 0), g, c, "a", "b", 500, 3)
    assert 25 < p < 35 and lo > 0
    again = align.cluster_bootstrap_median_diff(v, g, c, "a", "b", 500, 3)
    assert again == align.cluster_bootstrap_median_diff(v, g, c, "a", "b", 500, 3)


def test_entry_time_is_record_time_minus_lane_time():
    p = align.pit_table(_pit(into_lap_s=80.0))
    assert p.loc[0, "t_pit"] - p.loc[0, "t_entry"] == pd.Timedelta(seconds=21.0)
    m = align.assign_laps(_msgs([LAP_S * 4 + 50]), align.lap_windows(_laps()))
    near = align.nearest_pit(m, p)
    assert abs(near.loc[0, "lag_entry_s"] - 9.0) < 1e-6 and abs(near.loc[0, "lag_s"] - 30.0) < 1e-6
