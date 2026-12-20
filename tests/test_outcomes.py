import pandas as pd

from rcl import outcomes

T0 = pd.Timestamp("2025-05-04 13:00", tz="UTC")


def _t(minutes):
    return T0 + pd.Timedelta(minutes=minutes)


def _windows(n_laps=40, drivers=("1", "2"), stop_at=None):
    rows = []
    for d in drivers:
        last = stop_at.get(d, n_laps) if stop_at else n_laps
        for lap in range(1, last + 1):
            rows.append({"session_key": 9, "driver_number": d, "lap_number": lap,
                         "t_start": _t(lap * 1.5), "t_end": _t(lap * 1.5 + 1.5), "is_pit_out_lap": False})
    w = pd.DataFrame(rows)
    w["session_key"] = w["session_key"].astype("Int64")
    return w


def _rc(msgs):
    return pd.DataFrame([{"session_key": 9, "date": _t(m).isoformat(), "message": txt, "category": cat}
                         for m, txt, cat in msgs])


def _stops(laps, driver="1", new=True):
    pits = pd.DataFrame({"session_key": pd.array([9] * len(laps), dtype="Int64"), "driver_number": driver,
                         "pit_lap": laps, "t_pit": [_t(l * 1.5 + 1.4) for l in laps],
                         "t_entry": [_t(l * 1.5 + 1.39) for l in laps], "lane_duration": 22.0})
    stints = pd.DataFrame({"session_key": 9, "driver_number": int(driver),
                           "stint_number": range(2, 2 + len(laps)), "lap_start": [l + 1 for l in laps]})
    if not new:
        stints = stints.iloc[0:0]
    return pits, stints


def _setup(msgs=(), laps=(20,), stop_at=None, weather=None):
    w = _windows(stop_at=stop_at)
    rc = _rc(msgs) if msgs else pd.DataFrame(columns=["session_key", "date", "message", "category"])
    per = outcomes.status_periods(rc, {9: _t(70)})
    st = outcomes.lap_status(w, per)
    pits, stints = _stops(list(laps))
    tab = outcomes.stops(pits, stints, per)
    tab, _ = outcomes.penalty_flags(tab, rc)
    rain = outcomes.rain_changes(weather) if weather is not None else pd.DataFrame(columns=["session_key", "t", "n_change"])
    last = w.groupby("session_key")["lap_number"].max().to_dict()
    return st, tab, last, rain, per


def _claim(lap, driver="1"):
    return pd.DataFrame({"source_id": ["c"], "session_key": [9], "driver_number": [int(driver)], "lap": [lap]})


def test_window_edges_corroborate_and_contradict():
    st, tab, last, rain, _ = _setup()
    for lap, want in [(17, "corroborated"), (21, "corroborated"), (16, "contradicted"), (22, "contradicted")]:
        got = outcomes.label(_claim(lap), (-1, 3), st, tab, last, rain).loc[0, "label"]
        assert got == want, (lap, got)


def test_stay_out_inverts():
    st, tab, last, rain, _ = _setup()
    assert outcomes.label(_claim(19), (0, 2), st, tab, last, rain, mode="stay").loc[0, "label"] == "contradicted"
    assert outcomes.label(_claim(10), (0, 2), st, tab, last, rain, mode="stay").loc[0, "label"] == "corroborated"


def test_exclusions_lap1_final_laps_no_lap():
    st, tab, last, rain, _ = _setup()
    assert outcomes.label(_claim(1), (-1, 3), st, tab, last, rain).loc[0, "reason"] == "lap_1"
    assert outcomes.label(_claim(35), (-1, 3), st, tab, last, rain).loc[0, "reason"] == "final_laps"
    assert outcomes.label(_claim(34), (-1, 3), st, tab, last, rain).loc[0, "reason"] is pd.NA or \
        outcomes.label(_claim(34), (-1, 3), st, tab, last, rain).loc[0, "label"] != "excluded"
    assert outcomes.label(_claim(None), (-1, 3), st, tab, last, rain).loc[0, "reason"] == "no_lap"


def test_vsc_text_is_not_sc_and_both_exclude():
    msgs = [(15.2, "VIRTUAL SAFETY CAR DEPLOYED", "SafetyCar"), (16.0, "VIRTUAL SAFETY CAR ENDING", "SafetyCar")]
    st, tab, last, rain, per = _setup(msgs)
    assert per["kind"].tolist() == ["VSC"]
    assert outcomes.label(_claim(9), (-1, 3), st, tab, last, rain).loc[0, "reason"] == "sc_vsc"
    assert outcomes.label(_claim(9), (-1, 3), st, tab, last, rain, keep_sc=True).loc[0, "label"] == "contradicted"
    assert outcomes.label(_claim(15), (-1, 3), st, tab, last, rain).loc[0, "label"] == "contradicted"


def test_red_flag_runs_to_restart_and_red_stop_is_not_a_stop():
    msgs = [(30.2, "RED FLAG", "Flag"), (31.0, "STANDING START", "Other")]
    st, tab, last, rain, per = _setup(msgs, laps=(20,))
    red = per[per["kind"] == "RED"].iloc[0]
    assert red["t1"] == _t(31.0)
    assert outcomes.label(_claim(18), (-1, 3), st, tab, last, rain).loc[0, "reason"] == "red_flag"
    pits = pd.DataFrame({"session_key": pd.array([9], dtype="Int64"), "driver_number": "1", "pit_lap": [20],
                         "t_pit": [_t(30.9)], "t_entry": [_t(30.25)], "lane_duration": 2400.0})
    stints = pd.DataFrame({"session_key": 9, "driver_number": 1, "stint_number": [2], "lap_start": [21]})
    t = outcomes.stops(pits, stints, per)
    assert t.loc[0, "new_stint"] and t.loc[0, "under_red"] and not t.loc[0, "is_stop"]


def test_no_new_stint_is_not_a_stop():
    pits, stints = _stops([20], new=False)
    per = outcomes.status_periods(pd.DataFrame(columns=["session_key", "date", "message", "category"]), {})
    t = outcomes.stops(pits, stints, per)
    assert not t.loc[0, "is_stop"]


def test_retirement_inside_window_excluded():
    st, tab, last, rain, _ = _setup(stop_at={"1": 25})
    assert outcomes.label(_claim(23), (-1, 3), st, tab, last, rain).loc[0, "reason"] == "retired"


def test_rain_change_excluded():
    weather = pd.DataFrame({"session_key": 9, "date": [_t(m).isoformat() for m in (0, 20, 31, 40)],
                            "rainfall": [0, 0, 1, 1]})
    st, tab, last, rain, _ = _setup(weather=weather)
    assert outcomes.label(_claim(19), (-1, 3), st, tab, last, rain).loc[0, "reason"] == "rain_change"
    assert outcomes.label(_claim(10), (-1, 3), st, tab, last, rain).loc[0, "label"] == "contradicted"


def test_penalty_flag_on_first_stop_after_message_and_sensitivity():
    msgs = [(10.0, "5 SECOND TIME PENALTY FOR CAR 1 (VER) - CAUSING A COLLISION", "Other")]
    st, tab, last, rain, _ = _setup(msgs, laps=(20, 30))
    assert tab["penalty_stop"].tolist() == [True, False]
    assert outcomes.label(_claim(19), (-1, 3), st, tab, last, rain, drop_penalty=True).loc[0, "label"] == "contradicted"


def test_unclosed_period_runs_to_session_end_and_unmatched_listed():
    rc = _rc([(5.0, "SAFETY CAR DEPLOYED", "SafetyCar"), (6.0, "MYSTERY FLAG", "Flag")])
    per = outcomes.status_periods(rc, {9: _t(70)})
    assert not per.loc[0, "closed"] and per.loc[0, "t1"] == _t(70)
    assert outcomes.unmatched(rc).index.tolist() == ["MYSTERY FLAG"]


def test_period_replaced_or_chequered_closes_it():
    rc = _rc([(5.0, "VSC DEPLOYED", "SafetyCar"), (6.0, "SAFETY CAR DEPLOYED", "SafetyCar"),
              (9.0, "RED FLAG", "Flag"), (40.0, "ROLLING START", "Other"),
              (50.0, "VIRTUAL SAFETY CAR DEPLOYED", "SafetyCar"), (52.0, "CHEQUERED FLAG", "Flag")])
    per = outcomes.status_periods(rc, {9: _t(70)}).set_index(["kind", "t0"])
    assert per.loc[("VSC", _t(5.0)), "t1"] == _t(6.0) and per.loc[("VSC", _t(5.0)), "end_by"] == "replaced"
    assert per.loc[("SC", _t(6.0)), "t1"] == _t(9.0) and per.loc[("SC", _t(6.0)), "end_by"] == "replaced"
    assert per.loc[("RED", _t(9.0)), "t1"] == _t(40.0) and per.loc[("RED", _t(9.0)), "end_by"] == "end_message"
    assert per.loc[("VSC", _t(50.0)), "t1"] == _t(52.0) and per.loc[("VSC", _t(50.0)), "end_by"] == "chequered"
    assert per["closed"].all()


def test_vsc_not_ended_by_its_own_kind_restart():
    rc = _rc([(5.0, "VSC DEPLOYED", "SafetyCar"), (5.5, "VSC DEPLOYED", "SafetyCar"), (7.0, "VSC ENDING", "SafetyCar")])
    per = outcomes.status_periods(rc, {9: _t(70)})
    assert len(per) == 1 and per.loc[0, "t1"] == _t(7.0)


def _pit(laps, driver="1"):
    return pd.DataFrame({"session_key": pd.array([9] * len(laps), dtype="Int64"), "driver_number": driver,
                         "pit_lap": laps, "t_pit": [_t(l * 1.5 + 1.4) for l in laps],
                         "t_entry": [_t(l * 1.5 + 1.39) for l in laps], "lane_duration": 22.0})


def _stint(starts, driver=1):
    return pd.DataFrame({"session_key": 9, "driver_number": driver, "stint_number": range(2, 2 + len(starts)),
                         "lap_start": starts})


def _no_periods():
    return outcomes.status_periods(pd.DataFrame(columns=["session_key", "date", "message", "category"]), {})


def test_stint_offsets_tolerated_and_strict_sensitivity():
    per = _no_periods()
    for start, want in [(20, True), (21, True), (22, True), (23, False), (19, False)]:
        t = outcomes.stops(_pit([20]), _stint([start]), per)
        assert bool(t.loc[0, "is_stop"]) == want, start
    assert not outcomes.stops(_pit([20]), _stint([22]), per, offsets=(1,)).loc[0, "is_stop"]


def test_one_stop_per_stint_start_prefers_offset_one():
    t = outcomes.stops(_pit([20, 21]), _stint([22]), _no_periods())
    assert t["is_stop"].tolist() == [False, True]
    assert t.loc[1, "stint_offset"] == 1


def test_stint_offset_distribution():
    d = outcomes.stint_offsets(_pit([20, 30, 40]), _stint([21, 32]))
    assert d.get(1.0) == 1 and d.get(2.0) == 1 and int(d[d.index.isna()].sum()) == 1


def test_unmatched_leaves_out_per_car_and_lists_pit_messages():
    rc = _rc([(1.0, "WAVED BLUE FLAG FOR CAR 44 (HAM) TIMED AT 14:02:03", "Flag"),
              (2.0, "CLEAR IN TRACK SECTOR 7", "Flag"), (3.0, "TRACK CLEAR", "Flag"),
              (4.0, "PIT LANE CLOSED", "Other"), (5.0, "GREEN LIGHT - PIT EXIT OPEN", "Flag"),
              (6.0, "ODD MESSAGE", "Flag")])
    assert outcomes.unmatched(rc).index.tolist() == ["ODD MESSAGE"]
    assert set(outcomes.pit_messages(rc).index) == {"PIT LANE CLOSED", "GREEN LIGHT - PIT EXIT OPEN"}


def test_stint_offset_picks_closest_to_one_not_lowest():
    d = outcomes.stint_offsets(_pit([20]), _stint([19, 21]))
    assert d.to_dict() == {1.0: 1}


def test_rain_check_with_sessions_out_of_time_order():
    w1 = _windows()
    w2 = w1.assign(session_key=pd.array([3] * len(w1), dtype="Int64"),
                   t_start=w1["t_start"] - pd.Timedelta(days=30), t_end=w1["t_end"] - pd.Timedelta(days=30))
    w = pd.concat([w1, w2], ignore_index=True)
    weather = pd.DataFrame({"session_key": [9, 9, 9, 3, 3],
                            "date": [_t(m).isoformat() for m in (0, 20, 31)] +
                                    [(_t(m) - pd.Timedelta(days=30)).isoformat() for m in (0, 40)],
                            "rainfall": [0, 0, 1, 0, 0]})
    per = _no_periods()
    st = outcomes.lap_status(w, per)
    pits, stints = _stops([20])
    tab, _ = outcomes.penalty_flags(outcomes.stops(pits, stints, per), pd.DataFrame(columns=["message"]))
    rain = outcomes.rain_changes(weather)
    last = w.groupby("session_key")["lap_number"].max().to_dict()
    c = pd.DataFrame({"source_id": ["a", "b"], "session_key": [9, 3], "driver_number": [1, 1], "lap": [19, 19]})
    lab = outcomes.label(c, (-1, 3), st, tab, last, rain)
    assert lab["reason"].tolist()[0] == "rain_change" and pd.isna(lab["reason"].tolist()[1])


def test_pit_lane_entry_closed_wording():
    rc = _rc([(14.0, "PIT LANE ENTRY CLOSED", "Other"), (16.0, "PIT LANE ENTRY OPEN", "Other")])
    per = outcomes.status_periods(rc, {9: _t(70)})
    assert per.loc[0, "kind"] == "PIT_CLOSED" and per.loc[0, "t1"] == _t(16.0)
    st, tab, last, rain, _ = _setup([(14.0, "PIT LANE ENTRY CLOSED", "Other"), (16.0, "PIT LANE ENTRY OPEN", "Other")])
    assert outcomes.label(_claim(8), (-1, 3), st, tab, last, rain).loc[0, "reason"] == "pit_closed"
