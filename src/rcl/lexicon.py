import hashlib
import json

import pandas as pd

from rcl import wer

VERSION = "v1"
CATEGORIES = ("PIT_NOW", "PIT_FUTURE", "STAY_OUT", "TYRE_NEG", "TYRE_POS", "ENERGY", "CODE")

_THIRD = "".join(f"(?<!\\b{w} )" for w in ("he", "hes", "she", "shes", "they", "theyre", "is", "has", "have", "had"))
_NEG = "(?<!\\bdont )(?<!\\bnot )(?<!\\bnever )"
_G = _THIRD + _NEG
_V = "(?:box|pit|boxing|pitting)"
_C = "(?:softs?|mediums?|hards?|inters?|intermediates?|wets?)"
_LATER = "(?:next lap|on lap \\d+|lap \\d+|in \\d+ laps?)"
_T = "(?:tyres?|rears|fronts|rubber|(?:front|rear) (?:left|right)|rear(?! wing)|softs?|mediums?|hards?|inters?)"
_NOT = "(?<!\\bnot )(?<!\\bnot too )(?<!\\bnot that )"
_W = ("(?:gone|dead|finished|destroyed|shot|cooked|overheating|overheated|graining|grained|blistering|"
      "blistered|degrading|falling off|dropping off|dropped off|fell off|struggling|wearing|worn|bad|terrible|"
      "awful|poor|dying|melting|too hot|hot(?! lap)|cold|not working|not great|not good|no good|are done|is done)")
_P = ("(?:good|fine|great|alright|all right|decent|mega|strong|holding up|holding on|still good|not bad|"
      "not too bad|plenty left|feel good|feeling good|in good shape)")

PATTERNS = {
    "PIT_NOW": [
        _G + "\\bbox box\\b",
        _G + f"\\b{_V}(?: in)? (?:this lap|right now|now)\\b",
        _G + f"\\b{_V}(?: in)?(?: at)?(?: the)? end of (?:this|the) lap\\b",
        _G + f"\\bbox (?:for|onto|on)(?: the)?(?: new)? {_C}\\b(?! {_LATER})",
        _G + "\\bbox (?:and )?confirm\\b",
        "\\bconfirm box\\b",
        _G + "\\b(?:bucks|fox|books) (?:box|bucks|fox|books)\\b",
        _G + "\\bbox (?:bucks|fox|books)\\b",
    ],
    "PIT_FUTURE": [
        _G + "\\b(?:box|pit|boxing|pitting|stop|stopping)(?: on| at)?(?: the)? next lap\\b",
        _G + f"\\b{_V}(?: on| at)? lap \\d+\\b",
        _G + f"\\b{_V} in (?:\\d+|a couple of|a couple|a few)(?: more)? laps?\\b",
        "\\b(?:\\d+|a couple of|a few)(?: more)? laps?(?: and| then| and then)(?: we)? (?:box|pit)\\b",
        _THIRD + "\\b(?:prepare|ready|standby|stand by|get ready)(?: to| for)?(?: the)? (?:box|pit|stop)\\b",
        "\\bbox opposite\\b",
        _G + f"\\bbox (?:for|onto|on)(?: the)?(?: new)? {_C} {_LATER}\\b",
    ],
    "PIT_FUTURE_UNLESS_NOW": [
        _G + f"\\b(?:were|we are|we will|well|lets|going to|gonna|plan to|planning to|plan is to) {_V}\\b",
    ],
    "STAY_OUT": [
        "\\bstay(?:ing)? out\\b(?! of)",
        "\\b(?:dont|not|never) (?:box|pit|boxing|pitting|stop|stopping)\\b(?! (?:push|pushing|the car))",
        "\\bno (?:box|pit|stop)\\b(?! box)",
        "\\b(?:box|the stop|pit stop)(?: is)? (?:cancelled|canceled|aborted|off)\\b",
        "\\b(?:cancel|abort)(?: the)? (?:box|stop|pit stop)\\b",
        "\\bextend(?:ing)?(?: the| this| your)? stint\\b",
        "\\b(?:were|we are|we will|well) extend(?:ing)?\\b",
    ],
    "TYRE_NEG": [
        f"\\b{_T}\\b(?: \\w+){{0,3}} {_NOT}{_W}\\b",
        f"\\b(?:struggling|losing|killing|destroying|cooking|overheating|no grip|zero grip|graining)"
        f"(?: with| on)?(?: the| my| these| those)? {_T}\\b",
        "\\b(?:no|zero|lost|losing)(?: the)? (?:grip|traction)\\b",
        "\\b(?:no|zero) (?:rears|fronts|rear(?! wing)|front end|front grip|rear grip)\\b",
        "\\blosing(?: the)? front(?: end)?\\b",
        "\\bgrain(?:ing|ed)\\b",
        "\\bblister(?:s|ing|ed)?\\b",
        "\\bflat spot(?:s|ted)?\\b",
        "\\b(?:deg|degradation) is (?:high|bad|big|massive|huge)\\b",
        "\\bhigh deg(?:radation)?\\b",
        "\\bcliff\\b",
    ],
    "TYRE_POS": [
        f"\\b{_T}\\b(?: \\w+){{0,3}} (?<!\\bnot )(?<!\\bno ){_P}\\b",
        f"\\b{_T} (?:are|is|feel|feels|feeling|look|looks|still)(?: still)? okay\\b",
        "\\bcan (?:go (?:longer|long|further|to the end)|run (?:longer|long|further|to the end)|extend)\\b",
        "\\bgrip is (?:good|okay|fine|great|decent)\\b",
        "\\b(?:good|plenty of) grip\\b",
        f"\\b(?:happy|good|fine|okay)(?: with| on)(?: the| my| these)? {_T}\\b",
    ],
    "ENERGY": [
        "\\bbatter(?:y|ies)\\b", "\\b(?:super )?clipping\\b", "\\bboost\\b", "\\bharvest(?:ing|ed)?\\b",
        "\\bdeploy(?:ment|ing|ed)?\\b", "\\benergy\\b", "\\bovertake (?:mode|button)\\b", "\\bsoc\\b",
        "\\bstate of charge\\b", "\\bmgu ?k\\b", "\\blift(?: and)? coast(?:ing)?\\b",
        "\\bregen(?:eration|erating)?\\b", "\\brecharg(?:e|es|ing|ed)\\b", "\\bderat(?:e|es|ing|ed)\\b",
        "\\bers\\b", "\\bmanual override\\b",
    ],
    "CODE": [
        "\\bplan (?:[a-h]|alpha|bravo|charlie|delta|echo|foxtrot)\\b",
        "\\bstrat(?: mode)? (?:\\d+|[a-h])\\b",
        "\\bstrategy (?:\\d+|[b-h])\\b",
        "\\bmode \\d+\\b",
        "\\b(?:engine|strat|pu|power unit|race) mode\\b",
    ],
}

PIT_SCREEN = ("\\b(?:box(?:es|ing|ed)?|bucks|fox|books|pit(?:s|ting|ted)?|stop(?:s|ping)?|stay(?:ing)? out|plan|"
              "extend(?:ing|ed)?|this lap|next lap|in lap|inlap|undercut|overcut|cover(?:ing)?|window)\\b")
TYRE_SCREEN = ("\\b(?:tyres?|rears?|fronts?|front end|rubber|grip|traction|deg|degradation|grain(?:ing|ed)?|"
               "blister\\w*|softs?|mediums?|hards?|inters?|intermediates?|wets?|slid(?:e|ing)|understeer|"
               "oversteer|balance|batter(?:y|ies)|energy|clipp\\w*|boost|harvest\\w*|deploy\\w*|ers|mgu|lift|"
               "coast\\w*|regen\\w*|recharg\\w*|derat\\w*|mode|strat\\w*|overtake)\\b")
STRATA = ("A1", "A2", "A3", "B", "C", "D")


def spec():
    """Frozen lexicon specification: version, patterns and screens."""
    return {"version": VERSION, "patterns": PATTERNS, "pit_screen": PIT_SCREEN, "tyre_screen": TYRE_SCREEN}


def spec_sha256():
    """SHA-256 of the lexicon specification as sorted-key JSON."""
    return hashlib.sha256(json.dumps(spec(), sort_keys=True).encode("utf-8")).hexdigest()


def normalised(texts):
    """Normalised transcript text (accuracy-test normalisation) joined with single spaces."""
    return pd.Series(texts).fillna("").map(lambda t: " ".join(wer.normalise(t)))


def _any(norm, pats):
    return pd.concat([norm.str.contains(p, regex=True) for p in pats], axis=1).any(axis=1)


def flags(norm):
    """Boolean claim categories per normalised text; an untimed stop statement is a future stop only without an immediate one."""
    norm = pd.Series(norm).reset_index(drop=True)
    out = {c: _any(norm, PATTERNS[c]) for c in CATEGORIES}
    out["PIT_FUTURE"] = out["PIT_FUTURE"] | (_any(norm, PATTERNS["PIT_FUTURE_UNLESS_NOW"]) & ~out["PIT_NOW"])
    f = pd.DataFrame(out)
    f["OTHER"] = ~f[list(CATEGORIES)].any(axis=1)
    return f


def strata(norm, f):
    """Sampling stratum per text: A1 immediate, A2 future, A3 stay out, B pit screen, C tyre/energy/code, D rest."""
    norm = pd.Series(norm).reset_index(drop=True)
    pit = norm.str.contains(PIT_SCREEN, regex=True)
    tyre = norm.str.contains(TYRE_SCREEN, regex=True) | f[["TYRE_NEG", "TYRE_POS", "ENERGY", "CODE"]].any(axis=1)
    s = pd.Series("D", index=f.index)
    for name, sel in (("C", tyre), ("B", pit), ("A3", f["STAY_OUT"]), ("A2", f["PIT_FUTURE"]),
                      ("A1", f["PIT_NOW"])):
        s[sel.to_numpy()] = name
    return s
