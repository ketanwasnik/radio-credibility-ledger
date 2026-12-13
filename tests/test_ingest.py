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


def _drivers():
    return pd.DataFrame({
        "driver_number": [1, 4, 16],
        "name_acronym": ["VER", "NOR", "LEC"],
        "team_name": ["Red Bull Racing", "McLaren", "Ferrari"],
    })


def test_identical_sources_all_matched():
    hf = _clips("hf", [10, 40, 70], ["1", "4", "16"])
    of = _clips("openf1", [10, 40, 70], ["1", "4", "16"])
    assert (ingest.nearest_partner(hf, of)["dt_s"].abs() <= TOL_S).all()


def test_day_shift_breaks_window_and_matching():
    hf = _clips("hf", [10 + 1440, 40 + 1440], ["1", "4"])
    of = _clips("openf1", [10, 40], ["1", "4"])
    assert not ingest.flag_window(hf, START, END, PRE, POST)["in_window"].any()
    assert not (ingest.nearest_partner(hf, of)["dt_s"].abs() <= TOL_S).any()


def test_wrong_driver_number_is_unmapped():
    clips = _clips("hf", [10, 40], ["1", "99"])
    assert ingest.attach_drivers(clips, _drivers())["driver_code"].isna().sum() == 1


def test_duplicate_marked_only_on_openf1():
    hf = _clips("hf", [10], ["1"])
    of = _clips("openf1", [10], ["1"])
    clips = pd.concat([hf, of], ignore_index=True)
    out = ingest.mark_duplicates(clips, ingest.nearest_partner(hf, of), TOL_S)
    assert out.loc[out["source"] == "hf", "dup_of"].isna().all()
    assert out.loc[out["source"] == "openf1", "dup_of"].notna().all()


def test_shifted_lap_base_detected():
    laps = pd.DataFrame({"lap_number": [1, 1], "date_start": ["2025-12-07T17:03:00Z"] * 2})
    med, n = ingest.lap1_offset_min(laps, START)
    assert n == 2 and abs(med - 243.0) < 1e-9


def test_missing_lap1_dates_give_zero_count():
    laps = pd.DataFrame({"lap_number": [1, 2], "date_start": [None, "2025-12-07T13:05:00Z"]})
    assert ingest.lap1_offset_min(laps, START)[1] == 0
