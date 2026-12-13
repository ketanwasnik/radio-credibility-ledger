import pandas as pd

from rcl import coverage, ingest

T0 = pd.Timestamp("2026-03-08T05:00:00Z")


def _sessions_payload(year, n):
    return pd.DataFrame({
        "session_key": list(range(year * 100 + 1, year * 100 + n + 1)),
        "date_start": [(T0 + pd.Timedelta(days=14 * i)).isoformat() for i in range(n)],
        "date_end": [(T0 + pd.Timedelta(days=14 * i, hours=2)).isoformat() for i in range(n)],
        "is_cancelled": [False] * n,
    })


def test_cache_avoids_second_request(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(ingest, "openf1_get",
                        lambda e, **p: calls.append(e) or pd.DataFrame({"a": [1]}))
    coverage.cached_get(tmp_path, "drivers", session_key=1)
    out = coverage.cached_get(tmp_path, "drivers", session_key=1)
    assert calls == ["drivers"] and len(out) == 1


def test_sealed_rounds_never_listed(tmp_path, monkeypatch):
    monkeypatch.setattr(coverage, "cached_get", lambda c, e, **p: _sessions_payload(p["year"], 20))
    s = coverage.race_sessions([2026], tmp_path, max_round={2026: 12})
    assert s["round"].max() == 12 and len(s) == 12


def test_cancelled_race_does_not_take_a_round(tmp_path, monkeypatch):
    payload = _sessions_payload(2026, 5)
    payload.loc[1, "is_cancelled"] = True
    monkeypatch.setattr(coverage, "cached_get", lambda c, e, **p: payload)
    s = coverage.race_sessions([2026], tmp_path)
    assert list(s["round"]) == [1, 2, 3, 4] and 202602 not in set(s["session_key"])


def _clip(source, sid, key, number, minutes):
    return {"source": source, "source_id": sid, "session_key": key, "driver_number": number,
            "t_msg_utc": T0 + pd.Timedelta(minutes=minutes), "audio_ref": sid}


def test_same_driver_same_time_other_session_not_matched():
    hf = pd.DataFrame([_clip("hf", "h1", 1, "4", 10)])
    of = pd.DataFrame([_clip("openf1", "o1", 2, "4", 10)])
    hf["session_key"] = hf["session_key"].astype("Int64")
    of["session_key"] = of["session_key"].astype("Int64")
    assert coverage.overlap_pairs(hf, of)["dt_s"].isna().all()


def test_hf_race_without_session_is_unmatched():
    hf = pd.DataFrame({"race_id": ["2021_X", "2025_Y"], "season": [2021, 2025],
                       "t_msg_utc": [pd.Timestamp("2021-05-01T13:00:00Z"), T0]})
    sessions = pd.DataFrame({"session_key": pd.array([1], dtype="Int64"),
                             "date_start": [T0]})
    m = coverage.match_hf_races(hf, sessions).set_index("race_id")
    assert m.loc["2021_X", "n_candidates"] == 0 and pd.isna(m.loc["2021_X", "session_key"])
    assert m.loc["2025_Y", "session_key"] == 1


def test_night_race_matched_by_clip_time_not_local_date():
    start = pd.Timestamp("2025-11-23T04:00:00Z")
    hf = pd.DataFrame({"race_id": ["2025_Las_Vegas_Grand_Prix"] * 3, "season": [2025] * 3,
                       "session_date": ["2025-11-21"] * 3,
                       "t_msg_utc": [start + pd.Timedelta(minutes=m) for m in (5, 40, 90)]})
    sessions = pd.DataFrame({"session_key": pd.array([7], dtype="Int64"), "date_start": [start]})
    m = coverage.match_hf_races(hf, sessions)
    assert m.loc[0, "session_key"] == 7 and m.loc[0, "n_candidates"] == 1


def test_session_without_clips_counts_zero():
    sessions = pd.DataFrame({"session_key": pd.array([1, 2], dtype="Int64"), "season": 2026,
                             "round": [1, 2], "date_start": [T0, T0], "date_end": [T0, T0]})
    clips = pd.DataFrame([_clip("openf1", "o1", 1, "4", 10)])
    clips["session_key"] = clips["session_key"].astype("Int64")
    clips = clips.assign(in_window=True, dup_of=pd.NA, team="McLaren")
    out = coverage.per_session_counts(sessions, clips).set_index("round")
    assert out.loc[1, "n_openf1_window"] == 1 and out.loc[2, "n_openf1_window"] == 0
