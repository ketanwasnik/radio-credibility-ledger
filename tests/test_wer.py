import itertools
from functools import lru_cache

import numpy as np
import pandas as pd
import pytest

from rcl import wer


@pytest.mark.parametrize("text,expected", [
    ("Box, box! Box this lap.", "box box box this lap"),
    ("Uh, the TIRES are gone", "the tyres are gone"),
    ("gap is twenty five seconds", "gap is 25 seconds"),
    ("gap is 1.5, push", "gap is 1.5 push"),
    ("you're P two, plan-B", "youre p2 plan b"),
    ("okay [inaudible] stay out", "okay stay out"),
    ("Ok, copy", "okay copy"),
    ("lap thirty", "lap 30"),
])
def test_normalise(text, expected):
    assert " ".join(wer.normalise(text)) == expected


def test_normalise_same_meaning_same_tokens():
    assert wer.normalise("We're P2. Tires OK") == wer.normalise("we're p two, tyres okay")


@pytest.mark.parametrize("ref,hyp,sdi", [
    ("box box box", "box box", (0, 1, 0)),
    ("box this lap", "box next lap", (1, 0, 0)),
    ("stay out", "stay out now", (0, 0, 1)),
    ("", "copy", (0, 0, 1)),
    ("copy that", "", (0, 2, 0)),
    ("plan b plan b", "plan b plan b", (0, 0, 0)),
])
def test_edit_counts_known_cases(ref, hyp, sdi):
    assert wer.edit_counts(ref.split(), hyp.split()) == sdi


def _lev(a, b):
    @lru_cache(None)
    def f(i, j):
        if i == 0 or j == 0:
            return i + j
        return min(f(i - 1, j - 1) + (a[i - 1] != b[j - 1]), f(i - 1, j) + 1, f(i, j - 1) + 1)
    return f(len(a), len(b))


def test_edit_counts_total_equals_independent_levenshtein():
    rng = np.random.default_rng(0)
    vocab = ["box", "plan", "b", "stay", "out", "copy"]
    for _ in range(300):
        a = tuple(rng.choice(vocab, size=rng.integers(0, 7)))
        b = tuple(rng.choice(vocab, size=rng.integers(0, 7)))
        s, d, i = wer.edit_counts(list(a), list(b))
        assert s + d + i == _lev(a, b) and len(a) - s - d >= 0


def test_keyword_counts():
    toks = wer.normalise("Box box, boxing now. Plan B, planned. Tires gone, battery low, batteries. Staying out")
    assert wer.keyword_counts(toks) == {"box": 3, "plan": 1, "tyres": 1, "battery": 2, "stay out": 1}


def test_wilson_reference_value():
    lo, hi = wer.wilson(9, 10, z=1.959963984540054)
    assert abs(lo - 0.5958) < 1e-3 and abs(hi - 0.9821) < 1e-3


def test_bootstrap_reproducible_and_brackets_point():
    num = np.array([1, 2, 0, 3, 1, 0, 2])
    den = np.array([5, 6, 4, 7, 5, 3, 6])
    a = wer.bootstrap_ratio(num, den, 500, seed=1)
    assert a == wer.bootstrap_ratio(num, den, 500, seed=1)
    assert a[0] <= num.sum() / den.sum() <= a[1]


def _pool():
    rows = []
    for y, n_drv, per in [(2019, 6, 20), (2024, 10, 15), (2026, 3, 8)]:
        for d in range(n_drv):
            for k in range(per):
                rows.append({"source_id": f"{y}_{d}_{k}", "season": y, "driver_number": str(d)})
    return pd.DataFrame(rows)


def test_year_quota_sums_and_is_balanced():
    q = wer.year_quota([2019, 2024, 2026, 2018], 10, seed=4)
    assert sum(q.values()) == 10 and set(q.values()) == {2, 3}


def test_stratified_draw_quota_spread_exclusion_and_reproducible():
    pool = _pool()
    s = wer.stratified_draw(pool, 24, seed=5, exclude=["2024_0_0"])
    assert s["season"].value_counts().to_dict() == {2019: 8, 2024: 8, 2026: 8}
    per_drv = s.groupby(["season", "driver_number"]).size()
    assert per_drv.loc[2019].max() - per_drv.loc[2019].min() <= 1
    assert per_drv.loc[2024].max() == 1
    assert "2024_0_0" not in set(s["source_id"])
    s2 = wer.stratified_draw(pool.sample(frac=1.0, random_state=2), 24, seed=5, exclude=["2024_0_0"])
    assert list(s["source_id"]) == list(s2["source_id"])



def test_gaps_mark_inaudible_positions():
    assert wer.normalise_with_gaps("Box [inaudible] this lap") == ["box", wer.GAP, "this", "lap"]


@pytest.mark.parametrize("ref,hyp,sdi", [
    ("box <gap> lap", "box box now this lap", (0, 0, 0)),
    ("<gap>", "", (0, 0, 0)),
    ("box this lap", "box now lap", (1, 0, 0)),
    ("copy <gap>", "copy that mate", (0, 0, 0)),
    ("box <gap> lap", "lap", (0, 1, 0)),
])
def test_gap_alignment_known_cases(ref, hyp, sdi):
    assert wer.edit_counts_gap(ref.split(), hyp.split()) == sdi


def test_gap_alignment_equals_plain_alignment_without_gaps():
    rng = np.random.default_rng(1)
    vocab = ["box", "plan", "b", "stay", "out"]
    for _ in range(200):
        a = list(rng.choice(vocab, size=rng.integers(0, 6)))
        b = list(rng.choice(vocab, size=rng.integers(0, 6)))
        assert sum(wer.edit_counts_gap(a, b)) == sum(wer.edit_counts(a, b))


def test_gap_never_scores_worse_than_dropping_it():
    rng = np.random.default_rng(2)
    vocab = ["box", "plan", "stay", "out", wer.GAP]
    for _ in range(200):
        a = list(rng.choice(vocab, size=rng.integers(1, 6)))
        b = list(rng.choice(vocab[:-1], size=rng.integers(0, 7)))
        assert sum(wer.edit_counts_gap(a, b)) <= sum(wer.edit_counts([w for w in a if w != wer.GAP], b))


def test_max_ngram_repeat_flags_loops():
    assert wer.max_ngram_repeat("thank you thank you thank you thank you".split(), 2) == 4
    assert wer.max_ngram_repeat("box this lap".split()) == 1 and wer.max_ngram_repeat([]) == 0
