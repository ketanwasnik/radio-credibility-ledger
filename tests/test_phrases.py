import numpy as np
import pandas as pd
from scipy import stats

from rcl import phrases


def test_single_stratum_equals_hypergeometric_tail():
    p, e0, pmin = phrases.stratified_exact([5], [4], [30], [8])
    assert np.isclose(p, stats.hypergeom.sf(3, 30, 8, 5))
    assert np.isclose(e0, 5 * 8 / 30)
    assert np.isclose(pmin, stats.hypergeom.pmf(5, 30, 8, 5))


def test_exact_matches_brute_force_permutation():
    rng = np.random.default_rng(4)
    N, K, n = [12, 9, 15], [4, 2, 6], [3, 2, 4]
    x = [2, 1, 3]
    p, _, _ = phrases.stratified_exact(n, x, N, K)
    o = sum(x)
    hits = 0
    B = 40000
    for _ in range(B):
        tot = 0
        for Ns, Ks, ns in zip(N, K, n):
            ev = np.zeros(Ns, bool)
            ev[:Ks] = True
            tot += ev[rng.permutation(Ns)[:ns]].sum()
        hits += tot >= o
    assert abs(hits / B - p) < 4 * np.sqrt(p * (1 - p) / B)


def test_pmin_is_tail_at_maximum():
    p, _, pmin = phrases.stratified_exact([2, 3], [2, 3], [10, 10], [2, 3])
    assert np.isclose(p, pmin)


def test_bh_known_example():
    rej, adj = phrases.bh([0.01, 0.04, 0.03, 0.5], 0.10)
    assert rej.tolist() == [True, True, True, False]
    assert np.isclose(adj[0], 0.04)


def test_tarone_drops_untestable_and_keeps_strong():
    p = np.r_[1e-5, np.full(999, 0.5)]
    pmin = np.r_[1e-6, np.full(999, 0.3)]
    rej, _, kept = phrases.tarone_bh(p, pmin, 0.10)
    assert kept == 1 and rej[0] and not rej[1:].any()
    rej_plain, _ = phrases.bh(p, 0.10)
    assert rej_plain[0]


def test_tarone_never_rejects_what_cannot_be_rejected():
    p = np.full(50, 0.2)
    rej, _, _ = phrases.tarone_bh(p, np.full(50, 0.2), 0.10)
    assert not rej.any()


def _windows_pits():
    w = pd.DataFrame({"session_key": 1, "lap_number": np.arange(1, 31)})
    pits = pd.DataFrame({"session_key": [1], "driver_number": ["44"], "pit_lap": [10]})
    return w, pits


def test_event_window_edges_and_exclusions():
    w, pits = _windows_pits()
    msgs = pd.DataFrame({"source_id": list("abcdefgh"), "session_key": 1, "driver_number": 44, "team": "X",
                         "lap": [1, 6, 7, 11, 12, 27, 28, None]})
    m = phrases.discovery_messages(msgs, w, pits, -1, 3, 3)
    assert set(m["source_id"]) == {"b", "c", "d", "e", "f"}
    ev = m.set_index("source_id")["event"]
    assert not ev["b"] and ev["c"] and ev["d"] and not ev["e"] and not ev["f"]
    assert m.set_index("source_id").loc["c", "lead"] == 3


def test_candidates_drop_contained_gram_with_same_messages():
    ex = pd.DataFrame({"source_id": ["a", "a", "a", "b", "b", "b", "c"], "team": "X", "stratum": "s",
                       "event": True, "lead": 0,
                       "gram": ["plan", "b", "plan b", "plan", "b", "plan b", "plan"]})
    c = phrases.candidates(ex, 2)
    assert set(c["gram"]) == {"plan b", "plan"}


def test_plant_share_and_null():
    m = pd.DataFrame({"source_id": [f"m{i}" for i in range(40)], "team": "X", "event": [i < 10 for i in range(40)]})
    rng = np.random.default_rng(1)
    ids = phrases.plant(m, "team", "X", 8, 0.75, rng)
    ev = m.set_index("source_id")["event"]
    assert len(ids) == 8 and ev[ids].sum() == 6
    assert len(phrases.plant(m, "team", "X", 20, 1.0, rng)) == 0
    assert len(set(phrases.plant(m, "team", "X", 12, None, rng))) == 12


def test_lineage_merges_renamed_teams():
    out = phrases.team_lineage(["AlphaTauri", "RB", "Alfa Romeo", "Kick Sauber", "Ferrari"])
    assert out.tolist() == ["RB", "RB", "Sauber", "Sauber", "Ferrari"]


def test_garwood_contains_count():
    lo, hi = phrases.garwood(5)
    assert lo < 5 < hi and np.isclose(phrases.garwood(0)[0], 0.0)


def test_tarone_matches_loop_definition():
    rng = np.random.default_rng(9)
    for _ in range(50):
        pmin = 10 ** rng.uniform(-6, 0, 300)
        p = np.minimum(1, pmin * 10 ** rng.uniform(0, 3, 300))
        k = 1
        while (pmin <= 0.1 / k).sum() > k:
            k += 1
        _, _, kept = phrases.tarone_bh(p, pmin, 0.1)
        assert kept == int((pmin <= 0.1 / k).sum())


def test_lower_tail_complements_upper():
    n, x, N, K = [5, 4], [1, 2], [30, 20], [8, 9]
    up, _, _ = phrases.stratified_exact(n, x, N, K)
    up_next, _, _ = phrases.stratified_exact(n, [x[0] + 1, x[1]], N, K)
    low, lmin = phrases.stratified_exact_lower(n, x, N, K)
    assert np.isclose(low, 1 - up_next)
    assert np.isclose(lmin, stats.hypergeom.pmf(0, 30, 8, 5) * stats.hypergeom.pmf(0, 20, 9, 4))


def test_lead_quartiles_in_table():
    ex = pd.DataFrame({"source_id": [f"m{i}" for i in range(6)], "team": "X", "stratum": "s",
                       "event": [True, True, True, True, False, False], "lead": [0, 1, 2, 3, None, None],
                       "gram": "box"})
    tot = pd.DataFrame({"N": [6], "K": [4]}, index=["s"])
    t = phrases.test_table(ex, pd.DataFrame({"team": ["X"], "gram": ["box"]}), tot)
    assert t.loc[0, "lead"] == 1.5 and t.loc[0, "lead_q25"] == 0.75 and t.loc[0, "lead_q75"] == 2.25
