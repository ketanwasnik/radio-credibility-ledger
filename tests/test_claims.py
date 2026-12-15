import numpy as np
import pandas as pd

from rcl import claims

ORDER = ["A1", "A2", "A3", "B", "C", "D"]
CAPS = {"A1": 40, "A2": 35, "A3": 15, "B": 30, "C": 15, "D": 15}


def test_caps_overflow_alternates_b_then_d():
    n = claims.allocate_caps({"A1": 33, "A2": 30, "A3": 15, "B": 900, "C": 800, "D": 4000}, CAPS, ["B", "D"])
    assert sum(n.values()) == 150
    assert n["A1"] == 33 and n["A2"] == 30 and n["B"] == 36 and n["D"] == 21


def test_caps_never_exceed_stratum():
    n = claims.allocate_caps({"A1": 2, "A2": 1, "A3": 0, "B": 3, "C": 1, "D": 2}, CAPS, ["B", "D"])
    assert n == {"A1": 2, "A2": 1, "A3": 0, "B": 3, "C": 1, "D": 2}


def test_floor_prop_sums_and_floor():
    sizes = {"A1": 3, "A2": 2, "A3": 4, "B": 40, "C": 70, "D": 90}
    n = claims.allocate_floor_prop(sizes, 150, 15, ORDER)
    assert sum(n.values()) == 150
    assert n["A1"] == 3 and n["A2"] == 2 and n["A3"] == 4
    assert all(n[h] <= sizes[h] for h in ORDER) and min(n["B"], n["C"], n["D"]) >= 15


def test_floor_prop_census_when_small():
    sizes = {"A1": 3, "A2": 2, "A3": 4, "B": 40, "C": 30, "D": 50}
    assert claims.allocate_floor_prop(sizes, 150, 15, ORDER) == sizes


def _pool(n=500, seed=1):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"source_id": [f"c{i:04d}" for i in range(n)],
                         "key": rng.choice(["H1|A1", "H1|B", "H1|D"], n, p=[0.1, 0.3, 0.6])})


def test_ranks_order_free_and_main_reserve_disjoint():
    p = _pool()
    a = claims.stratum_ranks(p, "key", 6211)
    b = claims.stratum_ranks(p.sample(frac=1, random_state=3), "key", 6211)
    assert a.set_index("source_id")["rank"].equals(b.set_index("source_id")["rank"].loc[a["source_id"]])
    size = {"H1|A1": 10, "H1|B": 20, "H1|D": 5}
    main = claims.take(a, "key", {k: 0 for k in size}, size)
    res = claims.take(a, "key", size, {"H1|A1": 5, "H1|B": 5})
    assert main["key"].value_counts().to_dict() == size
    assert res["key"].value_counts().to_dict() == {"H1|A1": 5, "H1|B": 5}
    assert not set(main["source_id"]) & set(res["source_id"])


def _labelled(rows):
    return pd.DataFrame(rows, columns=["stratum", "N_h", "census", "pred_PIT_NOW", "true_PIT_NOW"])


def test_weighted_precision_recall_exact():
    df = _labelled([
        ("A", 10, True, True, True), ("A", 10, True, True, False),
        ("D", 100, False, False, True), ("D", 100, False, False, False),
    ])
    p, r = claims.precision_recall(df, "PIT_NOW")
    assert p == 0.5
    assert np.isclose(r, 5 / (5 + 50))


def test_bootstrap_collapses_when_all_census():
    df = _labelled([("A", 2, True, True, True), ("A", 2, True, False, True)])
    (plo, phi), (rlo, rhi) = claims.bootstrap_pr(df, "PIT_NOW", 200, 1)
    assert plo == phi == 1.0 and rlo == rhi == 0.5


def test_weighted_totals_unbiased_and_equal_weights_biased():
    rng = np.random.default_rng(11)
    sizes = {"A": 60, "B": 900, "D": 5000}
    prev = {"A": 0.9, "B": 0.05, "D": 0.004}
    hit = {"A": 0.95, "B": 0.10, "D": 0.0}
    pop = []
    for h, n in sizes.items():
        y = rng.random(n) < prev[h]
        x = (y & (rng.random(n) < hit[h])) | (~y & (rng.random(n) < (0.05 if h == "A" else 0.0)))
        pop.append(pd.DataFrame({"stratum": h, "N_h": n, "census": False, "pred_PIT_NOW": x, "true_PIT_NOW": y}))
    pop = pd.concat(pop, ignore_index=True)
    tp_true = float((pop["pred_PIT_NOW"] & pop["true_PIT_NOW"]).sum())
    ap_true = float(pop["true_PIT_NOW"].sum())
    tp, ap, naive = [], [], []
    for k in range(400):
        s = pop.groupby("stratum", group_keys=False).sample(n=40, random_state=k)
        a, _, c = claims._sums(s, "PIT_NOW", claims.stratum_weights(s))
        tp.append(a)
        ap.append(c)
        naive.append((s["pred_PIT_NOW"] & s["true_PIT_NOW"]).sum() / s["true_PIT_NOW"].sum())
    assert abs(np.mean(tp) / tp_true - 1) < 0.05
    assert abs(np.mean(ap) / ap_true - 1) < 0.10
    assert np.nanmean(naive) - tp_true / ap_true > 0.15
