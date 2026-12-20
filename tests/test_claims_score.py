import numpy as np
import pandas as pd

from rcl import claims


def _df(rows, cats=("PIT_NOW",)):
    cols = ["stratum", "N_h", "census"] + [f"{p}_{c}" for c in cats for p in ("pred", "true")]
    return pd.DataFrame(rows, columns=cols)


def test_confusion_sums_to_pool_size():
    df = _df([("A", 10, True, True, True), ("A", 10, True, True, False),
              ("D", 100, False, False, True), ("D", 100, False, False, False), ("D", 100, False, True, False)])
    w = claims.weighted_confusion(df, "PIT_NOW")
    assert np.isclose(sum(w.values()), 110)
    assert np.isclose(w["tp"], 5) and np.isclose(w["fn"], 100 / 3) and np.isclose(w["fp"], 5 + 100 / 3)


def test_confusion_matches_precision_recall():
    rng = np.random.default_rng(3)
    n = 120
    df = pd.DataFrame({"stratum": rng.choice(["A", "B", "D"], n), "census": False,
                       "pred_PIT_NOW": rng.random(n) < 0.4, "true_PIT_NOW": rng.random(n) < 0.3})
    df["N_h"] = df["stratum"].map({"A": 40, "B": 700, "D": 4000})
    w = claims.weighted_confusion(df, "PIT_NOW")
    p, r = claims.precision_recall(df, "PIT_NOW")
    assert np.isclose(p, w["tp"] / (w["tp"] + w["fp"])) and np.isclose(r, w["tp"] / (w["tp"] + w["fn"]))


def test_claim_share_counts_category_pairs():
    df = _df([("A", 2, True, True, True, True, True), ("D", 30, False, False, True, False, False),
              ("D", 30, False, False, False, False, False)], cats=("PIT_NOW", "TYRE_NEG"))
    share = claims.claim_share_in(df, ["PIT_NOW", "TYRE_NEG"], df["stratum"].eq("D"))
    assert np.isclose(share, 15 / (2 * 2 + 15))


def test_claim_share_nan_without_claims():
    df = _df([("D", 30, False, False, False)])
    assert np.isnan(claims.claim_share_in(df, ["PIT_NOW"], [True]))


def test_speaker_counts_ignores_unknown_and_empty():
    lab = pd.DataFrame({"speakers": ["PIT_NOW:engineer;TYRE_NEG:driver", "", "PIT_NOW:both", "XYZ:driver",
                                     "PIT_NOW:nobody", None]})
    s = claims.speaker_counts(lab, ["PIT_NOW", "TYRE_NEG"])
    assert s["PIT_NOW"] == {"driver": 0, "engineer": 1, "both": 1, "unclear": 0}
    assert s["TYRE_NEG"]["driver"] == 1
