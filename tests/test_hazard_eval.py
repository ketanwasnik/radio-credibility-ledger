import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import evaluate_hazard as ev  # noqa: E402


def _git(repo, *args):
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    for f in ("src/rcl/hazard.py", "scripts/evaluate_hazard.py", "scripts/run_hazard_dev.py", "results/notes.txt"):
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / f).write_text("x\n")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "t@t")
    _git(tmp_path, "config", "user.name", "t")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "before")
    (tmp_path / "results/hazard_frozen.json").write_text("{}\n")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "freeze")
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=tmp_path, capture_output=True, text=True).stdout.strip()
    monkeypatch.setattr(ev, "ROOT", tmp_path)
    monkeypatch.setattr(ev, "OUT", tmp_path / "results/hazard_test.json")
    return tmp_path, head


def test_guards_pass_on_clean_tree_after_unrelated_commit(repo):
    root, h = repo
    (root / "results/notes.txt").write_text("y\n")
    _git(root, "commit", "-qam", "notes")
    (root / "data").mkdir()
    (root / "data/x.parquet").write_text("")
    assert ev.guards(h) == h


@pytest.mark.parametrize("change", ["src/rcl/hazard.py", "scripts/evaluate_hazard.py", "results/hazard_frozen.json"])
def test_guards_refuse_a_guarded_file_changed_after_freeze(repo, change):
    root, h = repo
    (root / change).write_text("changed\n")
    _git(root, "commit", "-qam", "change")
    with pytest.raises(SystemExit, match="changed since the freeze"):
        ev.guards(h)


def test_guards_refuse_uncommitted_changes_existing_result_and_bad_hash(repo):
    root, h = repo
    (root / "results/notes.txt").write_text("dirty\n")
    with pytest.raises(SystemExit, match="uncommitted"):
        ev.guards(h)
    _git(root, "checkout", "-q", "results/notes.txt")
    (root / "results/hazard_test.json").write_text("{}")
    with pytest.raises(SystemExit, match="evaluated once"):
        ev.guards(h)
    (root / "results/hazard_test.json").unlink()
    with pytest.raises(SystemExit, match="not a commit"):
        ev.guards("zzz")


def test_guards_refuse_a_commit_without_the_frozen_model(repo):
    root, _ = repo
    before = subprocess.run(["git", "rev-parse", "HEAD~1"], cwd=root, capture_output=True, text=True).stdout.strip()
    with pytest.raises(SystemExit):
        ev.guards(before)


def _rows(n_races=12, per=400, seed=0):
    rng = np.random.default_rng(seed)
    n = n_races * per
    return pd.DataFrame({"session_key": np.repeat(np.arange(n_races), per), "driver_number": "1",
                         "lap_number": np.tile(np.arange(per), n_races), "race": np.repeat(np.arange(n_races), per),
                         "y": (rng.random(n) < 0.04).astype(int), "sc": False, "vsc": False, "no_cov": 0.0})


def _frozen(floor):
    return {"train_event_rate": 0.04, "noise_floor_q95": floor,
            "models": {m: {"tau": 0.5} for m in ("B", "R", "R_T", "R_X")}}


def test_decision_rule_needs_interval_above_zero_and_floor():
    d = _rows()
    y = d["y"].to_numpy(float)
    base = np.full(len(d), 0.04)
    noise = np.random.default_rng(2).normal(0, 0.012, len(d))
    good = np.clip(base + 0.03 * (y - 0.04) + noise, 1e-4, 1)
    preds = {"B": base, "R": good, "R_T": good, "R_X": base}
    rep, _ = ev.evaluate(d, preds, _frozen(0.0002), np.random.default_rng(1))
    assert rep["decision"]["radio_improves"] and rep["bss_R_vs_B_ci95"][0] > 0
    rep, _ = ev.evaluate(d, preds, _frozen(1.0), np.random.default_rng(1))
    assert not rep["decision"]["radio_improves"] and rep["decision"]["a_lower_ci_above_0"]
    same = {"B": base, "R": base, "R_T": base, "R_X": base}
    rep, _ = ev.evaluate(d, same, _frozen(-1.0), np.random.default_rng(1))
    assert not rep["decision"]["radio_improves"] and rep["bss_R_vs_B"] == 0.0
