import numpy as np
import pandas as pd
import pytest

from rcl import hazard, outcomes

T0 = pd.Timestamp("2025-05-04 13:00", tz="UTC")
LAP_S = 90.0


def _race(key, n_laps=30, drivers=("1", "2", "3"), stagger_s=2.0, day=0):
    rows = []
    for i, d in enumerate(drivers):
        for lap in range(1, n_laps + 1):
            t = T0 + pd.Timedelta(days=day, seconds=(lap - 1) * LAP_S + i * stagger_s)
            rows.append({"session_key": key, "driver_number": d, "lap_number": lap, "t_start": t,
                         "t_end": t + pd.Timedelta(seconds=LAP_S), "is_pit_out_lap": False})
    w = pd.DataFrame(rows)
    w["session_key"] = w["session_key"].astype("Int64")
    w["lap_number"] = w["lap_number"].astype("Int64")
    for c in ("t_start", "t_end"):
        w[c] = w[c].dt.as_unit("us")
    return w


def _stops(key, items, lane=22.0):
    return pd.DataFrame({"session_key": pd.array([key] * len(items), dtype="Int64"),
                         "driver_number": [d for d, _ in items], "pit_lap": [l for _, l in items],
                         "lane_duration": lane, "is_stop": True, "penalty_stop": False})


def _stints(key, plan):
    rows = []
    for d, stints in plan.items():
        for n, (start, comp) in enumerate(stints, 1):
            rows.append({"session_key": key, "driver_number": int(d), "stint_number": n, "lap_start": start,
                         "compound": comp, "tyre_age_at_start": 0})
    return pd.DataFrame(rows)


def _status(w, periods=None):
    p = periods if periods is not None else pd.DataFrame(columns=["session_key", "kind", "t0", "t1"])
    return outcomes.lap_status(w, p)


def _msg(key, d, lap, w, pit_any=False, phrase=False, offset_s=10.0):
    t = w[(w["session_key"] == key) & (w["driver_number"] == d) & (w["lap_number"] == lap)]["t_start"].iloc[0]
    return {"session_key": key, "driver_number": d, "lap": lap, "t_msg_utc": t + pd.Timedelta(seconds=offset_s),
            "pit_any": float(pit_any), "stay_out": 0.0, "phrase": float(phrase)}


def test_risk_set_drops_lap_one_final_laps_and_red_flag_and_marks_in_lap():
    w = _race(9)
    red = pd.DataFrame({"session_key": pd.array([9], dtype="Int64"), "kind": ["RED"],
                        "t0": [w.loc[(w["driver_number"] == "1") & (w["lap_number"] == 10), "t_start"].iloc[0]
                               + pd.Timedelta(seconds=5)],
                        "t1": [w.loc[(w["driver_number"] == "1") & (w["lap_number"] == 11), "t_start"].iloc[0]
                               + pd.Timedelta(seconds=5)]})
    r = hazard.risk_set(w, _status(w, red), _stops(9, [("1", 15)]))
    d1 = r[r["driver_number"] == "1"]
    assert d1["lap_number"].min() == 2 and d1["lap_number"].max() == 27
    assert not d1["lap_number"].isin([10, 11]).any()
    assert d1.loc[d1["lap_number"] == 15, "y"].item() == 1 and d1["y"].sum() == 1


def test_tyre_state_age_resets_and_compound_rule():
    w = _race(9)
    st = _stints(9, {"1": [(1, "MEDIUM"), (16, "MEDIUM"), (24, "HARD")], "2": [(1, "SOFT"), (10, "INTERMEDIATE")],
                     "3": [(1, "SOFT"), (12, "HARD")]})
    r = hazard.tyre_state(hazard.risk_set(w, _status(w), _stops(9, [])), st)
    get = lambda d, lap, c: r[(r["driver_number"] == d) & (r["lap_number"] == lap)][c].item()
    assert get("1", 15, "tyre_age") == 14 and get("1", 16, "tyre_age") == 0
    assert get("1", 20, "rule_unmet") and not get("1", 24, "rule_unmet")
    assert get("2", 9, "rule_unmet") and not get("2", 10, "rule_unmet")
    assert get("3", 11, "compound") == "SOFT" and get("3", 12, "compound") == "HARD"


def test_gap_behind_next_crossing_on_same_lap_and_cap():
    w = _race(9, stagger_s=2.0)
    g = hazard.gap_behind(w)
    lap5 = g[g["lap_number"] == 5].set_index("driver_number")["gap_behind"]
    assert lap5["1"] == pytest.approx(2.0) and lap5["2"] == pytest.approx(2.0)
    assert lap5["3"] == hazard.GAP_CAP_S
    w2 = _race(9, stagger_s=100.0)
    assert hazard.gap_behind(w2).query("lap_number == 5 and driver_number == '1'")["gap_behind"].item() == 60.0


def _sessions(keys, circuits, days):
    return pd.DataFrame({"session_key": pd.array(keys, dtype="Int64"), "circuit_key": circuits,
                         "date_start": [T0 + pd.Timedelta(days=d) for d in days], "season": 2025,
                         "round": range(1, len(keys) + 1)})


def test_pit_loss_uses_earlier_races_only():
    ss = _sessions([1, 2, 3], [7, 8, 7], [0, 10, 20])
    tab = pd.concat([_stops(1, [("1", 5)], lane=20.0), _stops(2, [("1", 5)], lane=30.0),
                     _stops(3, [("1", 5)], lane=99.0)])
    lo = hazard.pit_loss(tab, ss).set_index("session_key")
    assert lo.loc[1, "pit_loss"] == hazard.PIT_LOSS_FIRST_S and lo.loc[1, "pit_loss_src"] == "assumed"
    assert lo.loc[2, "pit_loss"] == 20.0 and lo.loc[2, "pit_loss_src"] == "all_earlier"
    assert lo.loc[3, "pit_loss"] == 20.0 and lo.loc[3, "pit_loss_src"] == "circuit"


def _radio(w, msgs, stops, covered=(9,), keep_echo=False):
    r = hazard.risk_set(w, _status(w), stops)
    f = hazard.radio_features(r, pd.DataFrame(msgs), w, hazard.out_laps(stops), set(covered), keep_echo=keep_echo)
    return r.join(f)


def test_message_reaches_only_later_laps():
    w = _race(9)
    r = _radio(w, [_msg(9, "1", 10, w)], _stops(9, []))
    d = r[r["driver_number"] == "1"].set_index("lap_number")
    assert d.loc[10, "m1"] == 0 and d.loc[11, "m1"] == 1 and d.loc[12, "m2"] == 1 and d.loc[13, "m1"] == 0
    assert d.loc[11, "m2"] == 0 and r[r["driver_number"] == "2"]["m1"].sum() == 0


def test_text_flags_look_back_three_laps():
    w = _race(9)
    r = _radio(w, [_msg(9, "1", 10, w, pit_any=True, phrase=True)], _stops(9, []))
    d = r[r["driver_number"] == "1"].set_index("lap_number")
    assert d.loc[[11, 12, 13], "pit_any"].eq(1).all() and d.loc[[10, 14], "pit_any"].eq(0).all()
    assert d.loc[13, "phrase"] == 1


def test_out_lap_echo_removed_unless_kept():
    w = _race(9)
    stops = _stops(9, [("1", 10)])
    msgs = [_msg(9, "1", 11, w, pit_any=True)]
    d = _radio(w, msgs, stops).query("driver_number == '1'").set_index("lap_number")
    assert d.loc[12, "m1"] == 0 and d.loc[12, "pit_any"] == 0
    k = _radio(w, msgs, stops, keep_echo=True).query("driver_number == '1'").set_index("lap_number")
    assert k.loc[12, "m1"] == 1


def test_no_coverage_race_gets_indicator_and_zero_features():
    w = _race(9)
    r = _radio(w, [_msg(9, "1", 10, w)], _stops(9, []), covered=())
    assert r["no_cov"].eq(1).all() and r["m1"].eq(0).all()
    assert np.allclose(r["log_rate"], np.log(hazard.RATE_FLOOR))


def test_base_rate_counts_laps_two_to_l_minus_three():
    w = _race(9, drivers=("1",))
    msgs = [_msg(9, "1", lap, w) for lap in (3, 4, 5, 6)]
    r = _radio(w, msgs, _stops(9, []))
    d = r.set_index("lap_number")
    rate_8 = (3 + hazard.SHRINK_LAPS * d.loc[8, "fleet_rate"]) / (4 + hazard.SHRINK_LAPS)
    assert d.loc[8, "log_rate"] == pytest.approx(np.log(rate_8 + hazard.RATE_FLOOR))
    assert d.loc[8, "fleet_rate"] == pytest.approx(4 / 6)


def test_fleet_rate_ignores_messages_stamped_after_lap_start():
    w = _race(9, drivers=("1", "2"), stagger_s=60.0)
    msgs = [_msg(9, "1", 5, w, offset_s=80.0)]
    r = _radio(w, msgs, _stops(9, []))
    t_msg = msgs[0]["t_msg_utc"]
    before = r[r["t_start"] <= t_msg]
    assert before["fleet_rate"].eq(0).all()
    assert r[r["t_start"] > t_msg]["fleet_rate"].gt(0).all()


def _features_for(races, msgs, sessions, upto):
    keep = [k for k in races if k <= upto]
    w = pd.concat([races[k]["w"] for k in keep], ignore_index=True)
    tab = pd.concat([races[k]["stops"] for k in keep], ignore_index=True)
    st = pd.concat([races[k]["stints"] for k in keep], ignore_index=True)
    ss = sessions[sessions["session_key"].isin(keep)]
    rows, _ = hazard.assemble(w, _status(w), tab, st, None, ss, hazard.pit_loss(tab, ss))
    m = pd.DataFrame([x for x in msgs if x["session_key"] in keep])
    f = hazard.radio_features(rows, m, w, hazard.out_laps(tab), set(m["session_key"]))
    return rows.join(f)


def test_features_of_a_race_do_not_change_when_later_races_are_deleted():
    races, msgs = {}, []
    for k, day in ((1, 0), (2, 10), (3, 20)):
        w = _race(k, day=day)
        races[k] = {"w": w, "stops": _stops(k, [("1", 12), ("2", 14)], lane=18.0 + 5 * k),
                    "stints": _stints(k, {"1": [(1, "SOFT"), (13, "HARD")], "2": [(1, "MEDIUM"), (15, "HARD")],
                                          "3": [(1, "HARD")]})}
        msgs += [_msg(k, "1", 10, w), _msg(k, "2", 9, w, pit_any=True)]
    ss = _sessions([1, 2, 3], [5, 6, 5], [0, 10, 20])
    full = _features_for(races, msgs, ss, upto=3)
    part = _features_for(races, msgs, ss, upto=2)
    cols = [c for c in full.columns if c not in ("pit_loss_src",)]
    a = full[full["session_key"] <= 2][cols].reset_index(drop=True)
    b = part[cols].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)


def test_fault_injection_future_message_would_change_features():
    w = _race(9)
    a = _radio(w, [_msg(9, "1", 10, w)], _stops(9, []))
    b = _radio(w, [_msg(9, "1", 10, w), _msg(9, "1", 11, w)], _stops(9, []))
    row = lambda r: r.query("driver_number == '1' and lap_number == 11")[["m1", "m2", "log_rate"]]
    pd.testing.assert_frame_equal(row(a).reset_index(drop=True), row(b).reset_index(drop=True))
    assert b.query("driver_number == '1' and lap_number == 12")["m1"].item() == 1


def test_ncs_basis_is_linear_beyond_the_outer_knots():
    knots = np.array([0.0, 2.0, 5.0, 9.0, 14.0])
    x = np.array([20.0, 25.0, 30.0, -10.0, -5.0, 0.0 - 20.0])
    b = hazard.ncs_basis(x, knots)
    assert b.shape == (6, 4)
    hi = hazard.ncs_basis(np.array([20.0, 25.0, 30.0]), knots)
    assert np.allclose(hi[2] - hi[1], hi[1] - hi[0])
    lo = hazard.ncs_basis(np.array([-30.0, -20.0, -10.0]), knots)
    assert np.allclose(lo[:, 1:], 0.0)


def test_fit_recovers_coefficient_and_drops_constant_columns():
    rng = np.random.default_rng(1)
    n = 40000
    x = rng.normal(size=n)
    y = rng.random(n) < 1 / (1 + np.exp(-(-3.0 + 0.7 * x)))
    X = pd.DataFrame({"const": 1.0, "x": x, "zero": 0.0})
    beta, se, info = hazard.fit(X, y)
    assert info["ok"] and not info["separation_suspect"] and info["dropped"] == ["zero"] and beta["zero"] == 0.0
    assert abs(beta["x"] - 0.7) < 4 * se["x"] and abs(beta["const"] + 3.0) < 4 * se["const"]
    assert np.allclose(hazard.predict(beta, X), 1 / (1 + np.exp(-(beta["const"] + beta["x"] * x))))


def test_metrics_known_values():
    y = np.array([0, 0, 1, 1])
    assert hazard.auc(np.array([0.1, 0.2, 0.3, 0.4]), y) == 1.0
    assert hazard.auc(np.array([0.4, 0.3, 0.2, 0.1]), y) == 0.0
    p_ref = np.full(4, 0.5)
    assert hazard.brier_skill(p_ref, p_ref, y) == 0.0
    assert hazard.brier_skill(np.array([0, 0, 1, 1.0]), p_ref, y) == 1.0
    assert hazard.alarm_threshold(np.arange(100) / 100, np.zeros(100), 0.10) == pytest.approx(0.891)
    assert np.isnan(hazard.calibration(np.full(4, 0.3), y)[1])


def test_race_bootstrap_point_matches_and_interval_contains_it():
    rng = np.random.default_rng(3)
    race = np.repeat(np.arange(12), 500)
    y = (rng.random(6000) < 0.05).astype(float)
    p_ref = np.full(6000, 0.05)
    p_new = np.clip(p_ref + 0.02 * (y - 0.05) + rng.normal(0, 0.005, 6000), 1e-4, 1)
    point, ci, draws = hazard.race_bootstrap(race, y, p_new, p_ref, 500, np.random.default_rng(4))
    assert point["bss"] == pytest.approx(hazard.brier_skill(p_new, p_ref, y))
    assert ci["bss"][0] <= point["bss"] <= ci["bss"][1] and len(draws) == 500


def test_hit_rates_in_lap_and_lap_before():
    d = pd.DataFrame({"session_key": 9, "driver_number": "1", "lap_number": [5, 6, 7, 8], "y": [0, 1, 0, 1]})
    hit, early = hazard.hit_rates(d, np.array([0.9, 0.1, 0.1, 0.9]), 0.5)
    assert hit == 0.5 and early == 1.0


def test_placebo_keeps_counts_and_moves_laps():
    w = _race(9, n_laps=40)
    msgs = pd.DataFrame([_msg(9, "1", lap, w) for lap in (10, 11, 30)] + [_msg(9, "2", 20, w)])
    s = hazard.placebo_shift(msgs, w, np.random.default_rng(0))
    assert s.groupby("driver_number").size().to_dict() == {"1": 3, "2": 1}
    d1 = s[s["driver_number"] == "1"].sort_values("t_msg_utc")["lap"].to_numpy()
    assert set(d1) != {10, 11, 30} and s["t_msg_utc"].notna().all()
    gaps = sorted((d1 - np.array([10, 11, 30])) % 40)
    assert gaps[0] == gaps[-1] and 5 <= gaps[0] <= 35


def test_message_flags_match_grams():
    m = pd.DataFrame({"text": ["Box this lap, box box", "stay out stay out", None],
                      "PIT_NOW": [True, False, None], "PIT_FUTURE": [False, False, None],
                      "STAY_OUT": [False, True, None]})
    f = hazard.message_flags(m, ["box this lap", "front wing"])
    assert f["phrase"].tolist() == [1.0, 0.0, 0.0] and f["pit_any"].tolist() == [1.0, 0.0, 0.0]
    assert f["stay_out"].tolist() == [0.0, 1.0, 0.0]


def _synthetic(n_races, seed, rise=2.5, base_msg=0.06, n_drivers=16, n_laps=55):
    rng = np.random.default_rng(seed)
    ws, tabs, sts, msgs, sess = [], [], [], [], []
    drivers = tuple(str(i) for i in range(1, n_drivers + 1))
    for k in range(1, n_races + 1):
        w = _race(k, n_laps=n_laps, drivers=drivers, stagger_s=1.5, day=7 * k)
        items, stints = [], {}
        for d in drivers:
            plan, age, lap = [(1, "MEDIUM")], 0, 2
            comp = ["HARD", "SOFT", "MEDIUM"]
            while lap <= n_laps - 3:
                age += 1
                if rng.random() < 1 / (1 + np.exp(-(-6.0 + 0.12 * age))):
                    items.append((d, lap))
                    plan.append((lap + 1, comp[len(plan) % 3]))
                    age = -1
                lap += 1
            stints[d] = plan
        stop_laps = {(d, l) for d, l in items}
        for d in drivers:
            for lap in range(2, n_laps + 1):
                near = (d, lap + 1) in stop_laps or (d, lap + 2) in stop_laps
                if rng.random() < base_msg * (rise if near else 1.0):
                    msgs.append(_msg(k, d, lap, w, offset_s=30.0))
        ws.append(w)
        tabs.append(_stops(k, items))
        sts.append(_stints(k, stints))
        sess.append(k)
    w, tab, st = pd.concat(ws, ignore_index=True), pd.concat(tabs, ignore_index=True), pd.concat(sts, ignore_index=True)
    ss = _sessions(sess, [k % 5 for k in sess], [7 * k for k in sess])
    return w, tab, st, pd.DataFrame(msgs), ss


def _table(w, tab, st, msgs, ss):
    rows, _ = hazard.assemble(w, _status(w), tab, st, None, ss, hazard.pit_loss(tab, ss))
    return rows.join(hazard.radio_features(rows, msgs, w, hazard.out_laps(tab), set(msgs["session_key"])))


def _fit_eval(d, train):
    knots = {"age": hazard.spline_knots(d.loc[train, "tyre_age"]),
             "progress": hazard.spline_knots(d.loc[train, "progress"])}
    p = {}
    for name in ("B", "R"):
        X = hazard.model_columns(d, knots, hazard.MODELS[name])
        beta, _, info = hazard.fit(X[train], d.loc[train, "y"])
        assert info["ok"]
        p[name] = (hazard.predict(beta, X), beta)
    test = ~train
    return hazard.brier_skill(p["R"][0][test], p["B"][0][test], d.loc[test, "y"]), p["R"][1]


def test_synthetic_end_to_end_planted_traffic_is_recovered_and_placebo_is_not_odds_ratio():
    w, tab, st, msgs, ss = _synthetic(24, seed=11)
    d = _table(w, tab, st, msgs, ss)
    assert 0.02 < d["y"].mean() < 0.06
    train = (d["session_key"] <= 16).to_numpy()
    _, beta = _fit_eval(d, train)
    assert np.exp(beta["m1"]) > 1.5 and np.exp(beta["m2"]) > 1.5
    sh = hazard.placebo_shift(msgs, w, np.random.default_rng(5))
    _, beta_p = _fit_eval(_table(w, tab, st, sh, ss), train)
    assert abs(beta_p["m1"]) < 0.5 * abs(beta["m1"]) and abs(beta_p["m2"]) < 0.5 * abs(beta["m2"])
