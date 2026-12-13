import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from rcl import audio, ingest


def _clips(rows):
    return pd.DataFrame(rows, columns=["source", "source_id", "season", "round", "dup_of"])


def test_sealed_guard_passes_open_rounds_and_history():
    c = _clips([("hf", "a", 2019, None, None), ("openf1", "u1", 2026, 12, None),
                ("hf", "b", 2024, 7, None)])
    audio.assert_sealed(c)


def test_sealed_guard_rejects_round_13():
    c = _clips([("openf1", "u1", 2026, 12, None), ("openf1", "u2", 2026, 13, None)])
    with pytest.raises(ValueError, match="1 clips of 2026"):
        audio.assert_sealed(c)


def test_sealed_guard_rejects_sealed_season_without_round():
    c = _clips([("openf1", "u1", 2026, None, None)])
    with pytest.raises(ValueError):
        audio.assert_sealed(c)


def test_kept_clips_drops_duplicates():
    c = _clips([("hf", "a", 2024, 3, None), ("openf1", "u1", 2024, 3, "a"),
                ("openf1", "u2", 2026, 5, None)])
    assert list(audio.kept_clips(c)["source_id"]) == ["a", "u2"]


def test_sample_reproducible_and_independent_of_row_order():
    c = _clips([("hf", f"id{i:03d}", 2024, 1, None) for i in range(100)])
    s1 = audio.sample_clips(c, 10, seed=7)
    s2 = audio.sample_clips(c.sample(frac=1.0, random_state=1), 10, seed=7)
    assert list(s1["source_id"]) == list(s2["source_id"])
    assert list(audio.sample_clips(c, 10, seed=8)["source_id"]) != list(s1["source_id"])


def _write_dataset(tmp_path, with_bytes=True):
    ids = [f"clip{i}" for i in range(5)]
    aud = [{"bytes": (f"mp3-{i}".encode() if with_bytes else None), "path": f"{i}.mp3"}
           for i in range(5)]
    t = pa.table({"id": ids, "audio": aud, "transcription": ["x"] * 5})
    pq.write_table(t, tmp_path / "train-0.parquet", row_group_size=2)
    return lambda f: open(tmp_path / f, "rb")


def test_row_group_index_lists_every_clip_once(tmp_path):
    opener = _write_dataset(tmp_path)
    idx = audio.row_group_index(opener, ["train-0.parquet"])
    assert list(idx["id"]) == [f"clip{i}" for i in range(5)]
    assert list(idx["row_group"]) == [0, 0, 1, 1, 2]
    assert (idx["rg_audio_bytes"] > 0).all()


def test_audio_extraction_returns_only_requested_bytes(tmp_path):
    opener = _write_dataset(tmp_path)
    idx = audio.row_group_index(opener, ["train-0.parquet"])
    out = audio.audio_from_row_groups(opener, idx, ["clip1", "clip4"])
    assert out == {"clip1": b"mp3-1", "clip4": b"mp3-4"}


def test_audio_extraction_rejects_unknown_id(tmp_path):
    opener = _write_dataset(tmp_path)
    idx = audio.row_group_index(opener, ["train-0.parquet"])
    with pytest.raises(KeyError):
        audio.audio_from_row_groups(opener, idx, ["clip1", "nope"])


def test_audio_extraction_rejects_path_only_audio(tmp_path):
    opener = _write_dataset(tmp_path, with_bytes=False)
    idx = audio.row_group_index(opener, ["train-0.parquet"])
    with pytest.raises(ValueError, match="no embedded audio bytes"):
        audio.audio_from_row_groups(opener, idx, ["clip2"])


class _Resp:
    def __init__(self, code, body=b""):
        self.status_code, self.content, self.headers = code, body, {"Retry-After": "0"}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


def test_fetch_retries_429_then_returns_body(monkeypatch):
    seq = iter([_Resp(429), _Resp(200, b"mp3")])
    monkeypatch.setattr(ingest, "MIN_REQUEST_SPACING_S", 0.0)
    monkeypatch.setattr(audio.requests, "get", lambda url, timeout: next(seq))
    assert audio.fetch_bytes("https://x/a.mp3") == b"mp3"


def test_fetch_raises_on_forbidden(monkeypatch):
    monkeypatch.setattr(ingest, "MIN_REQUEST_SPACING_S", 0.0)
    monkeypatch.setattr(audio.requests, "get", lambda url, timeout: _Resp(403))
    with pytest.raises(RuntimeError):
        audio.fetch_bytes("https://x/a.mp3")


def test_url_cache_avoids_second_request(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(audio, "fetch_bytes", lambda u: calls.append(u) or b"mp3")
    audio.cached_url_bytes("https://x/a.mp3", tmp_path)
    assert audio.cached_url_bytes("https://x/a.mp3", tmp_path) == b"mp3" and len(calls) == 1
