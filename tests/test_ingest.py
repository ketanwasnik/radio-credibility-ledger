import pandas as pd

from rcl import ingest

T0 = pd.Timestamp("2025-12-07T13:00:00Z")
START, END = T0, T0 + pd.Timedelta(hours=2)
PRE, POST = pd.Timedelta(minutes=15), pd.Timedelta(minutes=30)
TOL_S = 5.0


def _clips(source, offsets_min, numbers):
    return pd.DataFrame({
        "source": source,
        "source_id": [f"{source}{i}" for i in range(len(offsets_min))],
        "driver_number": numbers,
        "t_msg_utc": [T0 + pd.Timedelta(minutes=m) for m in offsets_min],
        "audio_ref": "x",
    })


def _results():
    return pd.DataFrame({
        "DriverNumber": ["1", "4", "16"],
        "Abbreviation": ["VER", "NOR", "LEC"],
        "TeamName": ["Red Bull Racing", "McLaren", "Ferrari"],
        "Position": [1.0, 2.0, 3.0],
    })


def test_identical_sources_all_matched():
    hf = _clips("hf", [10, 40, 70], ["1", "4", "16"])
    of = _clips("openf1", [10, 40, 70], ["1", "4", "16"])
    pairs = ingest.nearest_partner(hf, of)
    assert (pairs["dt_s"].abs() <= TOL_S).all()


def test_day_shift_breaks_window_and_matching():
    hf = _clips("hf", [10 + 1440, 40 + 1440], ["1", "4"])
    of = _clips("openf1", [10, 40], ["1", "4"])
    assert not ingest.flag_window(hf, START, END, PRE, POST)["in_window"].any()
    assert not (ingest.nearest_partner(hf, of)["dt_s"].abs() <= TOL_S).any()


def test_wrong_driver_number_is_unmapped():
    clips = _clips("hf", [10, 40], ["1", "99"])
    assert ingest.attach_drivers(clips, _results())["driver_code"].isna().sum() == 1


def test_duplicate_marked_only_on_openf1():
    hf = _clips("hf", [10], ["1"])
    of = _clips("openf1", [10], ["1"])
    clips = pd.concat([hf, of], ignore_index=True)
    out = ingest.mark_duplicates(clips, ingest.nearest_partner(hf, of), TOL_S)
    assert out.loc[out["source"] == "hf", "dup_of"].isna().all()
    assert out.loc[out["source"] == "openf1", "dup_of"].notna().all()


def test_local_time_base_detected():
    laps = pd.DataFrame({"LapNumber": [1, 1],
                         "LapStartDate": [pd.Timestamp("2025-12-07 17:03:00")] * 2})
    assert abs(ingest.lap1_offset_min(laps, START) - 243.0) < 1e-9
