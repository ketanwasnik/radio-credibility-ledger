import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from rcl import batch


def _row(sid):
    return {"source_id": sid, "ok": True, "error": "", "duration_s": 5.0, "text": "copy",
            "n_tokens": 2, "n_segments": 1, "t_s": 1.0, "done_utc": "t"}


def test_parts_round_trip_and_done_ids(tmp_path):
    batch.write_part([_row("a"), _row("b")], tmp_path, "x1")
    batch.write_part([_row("c")], tmp_path, "x2")
    assert batch.done_ids(tmp_path) == {"a", "b", "c"}
    assert sorted(batch.read_parts(tmp_path)["source_id"]) == ["a", "b", "c"]
    assert not list(tmp_path.glob(".*.tmp"))


def test_empty_dir_has_nothing_done(tmp_path):
    assert batch.done_ids(tmp_path) == set() and batch.read_parts(tmp_path).empty


def test_clip_written_twice_is_refused(tmp_path):
    batch.write_part([_row("a")], tmp_path, "x1")
    batch.write_part([_row("a")], tmp_path, "x2")
    with pytest.raises(ValueError, match="written twice"):
        batch.read_parts(tmp_path)


def test_tag_independent_of_order_and_distinct():
    assert batch.tag_for(["b", "a"]) == batch.tag_for(["a", "b"]) != batch.tag_for(["a", "c"])


def _dataset(tmp_path):
    ids = [f"c{i}" for i in range(7)]
    t = pa.table({"id": ids, "audio": [{"bytes": f"m{i}".encode(), "path": "p"} for i in range(7)]})
    pq.write_table(t, tmp_path / "train-0.parquet", row_group_size=3)
    return lambda f: open(tmp_path / f, "rb")


def test_row_groups_yield_only_wanted_and_skip_groups_without_any(tmp_path):
    opener = _dataset(tmp_path)
    got = list(batch.hf_row_groups(opener, ["train-0.parquet"], {"c1", "c6"}))
    assert [t for t, _ in got] == ["hf-train-0-000", "hf-train-0-002"]
    assert got[0][1] == {"c1": b"m1"} and got[1][1] == {"c6": b"m6"}


def test_table_hash_ignores_row_order_but_not_content():
    a = pd.DataFrame({"source_id": ["x", "y"], "text": ["box", "copy"]})
    h = batch.table_sha256(a, ["source_id", "text"])
    assert h == batch.table_sha256(a.iloc[::-1], ["source_id", "text"])
    b = a.assign(text=["box", "copy that"])
    assert h != batch.table_sha256(b, ["source_id", "text"])
