import json
import re
from pathlib import Path

import pandas as pd
import pytest

from rcl import align, lexicon

PREREG = Path(__file__).resolve().parents[1] / "prereg" / "claims_label.md"

CASES = [
    ("Box, box.", {"PIT_NOW"}),
    ("Box this lap, box this lap", {"PIT_NOW"}),
    ("No, box box", {"PIT_NOW"}),
    ("Box for softs", {"PIT_NOW"}),
    ("Box box, we're boxing", {"PIT_NOW"}),
    ("Pit at the end of this lap", {"PIT_NOW"}),
    ("We're boxing next lap", {"PIT_FUTURE"}),
    ("We're boxing", {"PIT_FUTURE"}),
    ("Box for softs next lap", {"PIT_FUTURE"}),
    ("Prepare to box", {"PIT_FUTURE"}),
    ("Box in two laps", {"PIT_FUTURE"}),
    ("Two more laps then box", {"PIT_FUTURE"}),
    ("Don't box, stay out.", {"STAY_OUT"}),
    ("We are not boxing", {"STAY_OUT"}),
    ("We're extending this stint", {"STAY_OUT"}),
    ("Okay, tyres are gone", {"TYRE_NEG"}),
    ("The rears are dead", {"TYRE_NEG"}),
    ("No grip at all", {"TYRE_NEG"}),
    ("I have no rears", {"TYRE_NEG"}),
    ("Struggling with the fronts", {"TYRE_NEG"}),
    ("Tyres are not too bad", {"TYRE_POS"}),
    ("Tyres feel okay", {"TYRE_POS"}),
    ("Can go longer on these", {"TYRE_POS"}),
    ("Battery is low, harvest", {"ENERGY"}),
    ("Super clipping in turn 4", {"ENERGY"}),
    ("Plan B, plan B", {"CODE"}),
    ("Strat mode 5", {"CODE"}),
    ("Stay out of trouble", set()),
    ("He's boxing next lap", set()),
    ("The car ahead is boxing next lap", set()),
    ("Verstappen boxed", set()),
    ("Well done mate", set()),
    ("Push this lap", set()),
    ("You clipped the kerb", set()),
    ("We're going to stop the car", set()),
    ("Rear wing is bad", set()),
    ("Don't stop pushing", set()),
]


def _cats(text):
    f = lexicon.flags(lexicon.normalised([text]))
    return {c for c in lexicon.CATEGORIES if f.loc[0, c]}


@pytest.mark.parametrize("text,expected", CASES)
def test_cases(text, expected):
    assert _cats(text) == expected


def test_other_is_complement():
    f = lexicon.flags(lexicon.normalised([t for t, _ in CASES]))
    assert (f["OTHER"] == ~f[list(lexicon.CATEGORIES)].any(axis=1)).all()


def test_every_alignment_call_is_pit_now():
    texts = ["box box", "box this lap", "box now", "okay box box box", "yeah box this lap please"]
    assert all(re.search(align.CALL_PATTERN, " ".join(lexicon.normalised([t])[0].split())) for t in texts)
    assert lexicon.flags(lexicon.normalised(texts))["PIT_NOW"].all()


def test_lexicon_matches_preregistration():
    block = PREREG.read_text().split("```json", 1)[1].split("```", 1)[0]
    assert json.loads(block) == json.loads(json.dumps(lexicon.spec()))
    assert lexicon.spec_sha256() in PREREG.read_text()


def test_injected_pattern_change_breaks_prereg_match(monkeypatch):
    changed = {k: list(v) for k, v in lexicon.PATTERNS.items()}
    changed["PIT_NOW"].append("\\bbox\\b")
    monkeypatch.setattr(lexicon, "PATTERNS", changed)
    block = PREREG.read_text().split("```json", 1)[1].split("```", 1)[0]
    assert json.loads(block) != json.loads(json.dumps(lexicon.spec()))


def test_strata_priority():
    texts = ["box box stay out", "box next lap", "stay out", "push this lap", "tyres", "copy that"]
    n = lexicon.normalised(texts)
    assert list(lexicon.strata(n, lexicon.flags(n))) == ["A1", "A2", "A3", "B", "C", "D"]


def test_index_independent():
    n = pd.Series(lexicon.normalised(["box box", "tyres are gone"]).to_numpy(), index=[10, 3])
    assert list(lexicon.flags(n)["PIT_NOW"]) == [True, False]
