import re

import numpy as np
import pandas as pd

UNITS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
         "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
         "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
         "nineteen": 19}
TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
        "eighty": 80, "ninety": 90}
FILLERS = {"uh", "um", "uhm", "er", "erm", "ah", "eh", "hmm", "mm", "mhm"}
SPELLING = {"tires": "tyres", "tire": "tyre", "ok": "okay"}
KEYWORDS = {
    "box": r"\bbox(?:ing|ed)?\b",
    "plan": r"\bplan\b",
    "tyres": r"\btyres?\b",
    "battery": r"\bbatter(?:y|ies)\b",
    "stay out": r"\bstay(?:ing)? out\b",
}
INAUDIBLE = re.compile(r"\[inaudible\]")
GAP = "<gap>"
_PUNCT = re.compile(r"(?!(?<=\d)\.(?=\d))[^\w\s]")


def _numbers(tokens):
    out, i = [], 0
    while i < len(tokens):
        w = tokens[i]
        if w in TENS and i + 1 < len(tokens) and UNITS.get(tokens[i + 1]) in range(1, 10):
            out.append(str(TENS[w] + UNITS[tokens[i + 1]]))
            i += 2
            continue
        if w in TENS:
            out.append(str(TENS[w]))
        elif w in UNITS:
            out.append(str(UNITS[w]))
        else:
            out.append(w)
        i += 1
    return out


def normalise(text):
    """Word tokens after case, punctuation, filler, spelling and number normalisation."""
    t = INAUDIBLE.sub(" ", str(text).lower().replace("’", "'"))
    t = re.sub(r"[-/]", " ", t).replace("'", "")
    t = _PUNCT.sub(" ", t)
    tokens = [SPELLING.get(w, w) for w in t.split() if w not in FILLERS]
    t = " ".join(_numbers(tokens))
    return re.sub(r"\bp (\d+)\b", r"p\1", t).split()


def edit_counts(ref, hyp):
    """Substitutions, deletions and insertions of the minimum word alignment (Levenshtein, 1966)."""
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), dtype=int)
    d[:, 0] = np.arange(n + 1)
    d[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]), d[i - 1, j] + 1, d[i, j - 1] + 1)
    s = dl = ins = 0
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i, j] == d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            s += ref[i - 1] != hyp[j - 1]
            i, j = i - 1, j - 1
        elif i > 0 and d[i, j] == d[i - 1, j] + 1:
            dl, i = dl + 1, i - 1
        else:
            ins, j = ins + 1, j - 1
    return int(s), int(dl), int(ins)


def normalise_with_gaps(text):
    """As normalise, but each [inaudible] becomes one gap token."""
    return [GAP if w == "inaudiblegap" else w
            for w in normalise(INAUDIBLE.sub(" inaudiblegap ", str(text).lower()))]


def edit_counts_gap(ref, hyp):
    """As edit_counts, but a gap token in ref absorbs any number of hyp words at no cost."""
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), dtype=int)
    op = np.zeros((n + 1, m + 1), dtype=int)
    d[0, :] = np.arange(m + 1)
    op[0, 1:] = 3
    for i in range(1, n + 1):
        gap = ref[i - 1] == GAP
        d[i, 0] = d[i - 1, 0] + (0 if gap else 1)
        op[i, 0] = 4 if gap else 2
        for j in range(1, m + 1):
            if gap:
                cand = [(d[i - 1, j], 4), (d[i, j - 1], 5)]
            else:
                cand = [(d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]), 1), (d[i - 1, j] + 1, 2),
                        (d[i, j - 1] + 1, 3)]
            d[i, j], op[i, j] = min(cand)
    s = dl = ins = 0
    i, j = n, m
    while i > 0 or j > 0:
        o = op[i, j]
        if o == 1:
            s += ref[i - 1] != hyp[j - 1]
            i, j = i - 1, j - 1
        elif o in (2, 4):
            dl += o == 2
            i -= 1
        else:
            ins += o == 3
            j -= 1
    return int(s), int(dl), int(ins)


def max_ngram_repeat(tokens, n=3):
    """Largest number of times any n-word sequence occurs in tokens."""
    grams = [tuple(tokens[k:k + n]) for k in range(len(tokens) - n + 1)]
    return max(pd.Series(grams).value_counts().max(), 0) if grams else 0


def keyword_counts(tokens):
    """Occurrences of each strategy keyword in normalised tokens."""
    t = " ".join(tokens)
    return {k: len(re.findall(p, t)) for k, p in KEYWORDS.items()}


def wilson(k, n, z=1.6448536269514722):
    """Wilson score interval for k of n (Wilson, 1927, JASA 22:209); default 90 % two-sided."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(c - h), float(c + h)


def bootstrap_ratio(num, den, n_boot, seed, q=(0.05, 0.95)):
    """Percentile interval of sum(num)/sum(den) under resampling of rows."""
    num, den = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(num), size=(n_boot, len(num)))
    r = num[idx].sum(axis=1) / den[idx].sum(axis=1)
    return tuple(float(x) for x in np.nanquantile(r, q))


def year_quota(years, n_total, seed):
    """Equal clips per year; the remainder goes to years chosen at random."""
    years = sorted(years)
    base, extra = divmod(n_total, len(years))
    lucky = set(np.random.default_rng(seed).permutation(len(years))[:extra])
    return {y: base + (k in lucky) for k, y in enumerate(years)}


def stratified_draw(clips, n_total, seed, exclude=()):
    """Equal allocation over seasons; within a season, round-robin over drivers in random order."""
    pool = clips[~clips["source_id"].isin(set(exclude))].sort_values("source_id")
    quota = year_quota(pool["season"].unique(), n_total, seed)
    rng = np.random.default_rng(seed)
    pool = pool.assign(_u=rng.random(len(pool))).sort_values("_u")
    pool["_r"] = pool.groupby(["season", "driver_number"]).cumcount()
    pool = pool.sort_values(["season", "_r", "_u"])
    pool["_k"] = pool.groupby("season").cumcount()
    take = pool["_k"] < pool["season"].map(quota)
    return pool[take].drop(columns=["_u", "_r", "_k"]).reset_index(drop=True)
