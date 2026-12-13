import pandas as pd

from rcl import ingest

T0 = "2025-12-07T13:00:00"


def _clips(source, unit):
    t = pd.Series(pd.to_datetime([T0, T0], utc=True)).dt.as_unit(unit)
    return pd.DataFrame({
        "source": source,
        "source_id": [f"{source}0", f"{source}1"],
        "driver_number": ["1", "4"],
        "t_msg_utc": t,
        "audio_ref": "x",
    })


def test_mixed_resolution_keys_still_match():
    pairs = ingest.nearest_partner(_clips("hf", "ns"), _clips("openf1", "us"))
    assert (pairs["dt_s"] == 0).all()


def test_parsed_clips_share_one_resolution():
    hf = ingest.hf_race_clips(pd.DataFrame({
        "id": ["a"], "racing_number": ["1"], "race_id": ["r"],
        "session_date": ["2025-12-07"], "message_timestamp": ["2025-12-07T13:00:00.123Z"],
    }), "r")
    of = ingest.openf1_clips(pd.DataFrame({
        "recording_url": ["u"], "driver_number": [1],
        "date": ["2025-12-07T13:00:00.123456+00:00"],
    }))
    assert hf["t_msg_utc"].dtype == of["t_msg_utc"].dtype
