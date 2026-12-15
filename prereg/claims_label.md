# Pre-registration: claim lexicon v1 and the blind labelling sample

## Scope
- Transcripts: `data/interim/transcripts_medium.parquet`, table hash over `source_id, ok, text, n_tokens` = `af2df60aeb719aa8b3de7af5906d3470637c3833e957c81e8f36e5f713f03997`. Message pool: `data/interim/messages_lap.parquet`, hash over `source_id, lap, is_call, is_box` = `d658b48acc3f468cc16c61cdb76b739d88ae7a51f9aba55fe52d5b2e6f85dbbb` (6,144 in-window messages, 2023 to 2026 round 12). Scripts stop if either hash differs or any 2026 row has no round or a round above 12.
- Unit: one clip. A clip carries a set of categories (PIT_NOW, PIT_FUTURE, STAY_OUT, TYRE_NEG, TYRE_POS, ENERGY, CODE); OTHER = none. Precision and recall are per category on clip-level presence.
- Lexicon v1: the regular expressions in the JSON block below, applied to the accuracy-test normalisation of the `medium` text joined with single spaces. An untimed stop statement (`PIT_FUTURE_UNLESS_NOW`) counts as PIT_FUTURE only when the clip has no PIT_NOW match. The lexicon was written without reading any transcript text; it uses only the normalisation rules, the M2 phrase counts and the M2 count of misheard doubled forms. It is frozen by this commit (`src/rcl/lexicon.py` must reproduce the block exactly; a test enforces it). Any change after labels are scored is v2 and is judged on a fresh blind sample, never on this one.
- Decisions: "plan B" and other plan letters are CODE, not PIT_FUTURE, because their meaning cannot be heard in the clip; whether they lead to stops is a question for phrase discovery. Driver and engineer speech are not separated in v1; the labeller records who said each claim, to measure how often the two are mixed. No learned layer in v1.

## Extract run (`scripts/run_claims_extract.py`)
Applies the lexicon to every transcript with `ok`, writes `data/interim/claims_lexicon.parquet` and its hash over `source_id` plus the seven category columns, and checks on the message pool:

| ID | Check | Bracket |
|---|---|---|
| X1 | PIT_NOW clips | 35 ≤ n ≤ 70 |
| X2 | PIT_FUTURE clips | 15 ≤ n ≤ 70 |
| X3 | STAY_OUT clips | 45 ≤ n ≤ 100 |
| X4 | TYRE_NEG share | 0.02 ≤ x ≤ 0.08 |
| X5 | ENERGY share 2026 / ENERGY share 2023–2025 | ≥ 2.0 |
| X6 | Share of M2 immediate calls (`is_call`) marked PIT_NOW | ≥ 0.95 |

Basis: X1 from the 36 M2 calls plus wider wording (about 8) and misheard doubled forms (at most 9), less any negated ones; X2 from about a fifth to a half of the 125 any-box messages that are not calls, plus "going to pit" forms; X3 from the 52 "stay out" messages plus "don't box" forms, less "stay out of"; X4 ASSUMED from the M1 hand sample, where "tyres" was the most frequent keyword (13 in 100 clips, not all complaints); X5 from the 2026 power-unit rules raising energy-management talk; X6 because every call pattern is inside PIT_NOW and only the negation and third-party guards can remove one. Failures stand and are reported; they do not stop the draw.

## Pool and strata
- Pool: the 6,144 messages minus every clip of the M1 hand sample (`data/interim/wer_sample.parquet`, main and reserve, usable or not). A lap is not required. Overlap with the 200 throughput clips is recorded, not excluded (those were never heard).
- Halves: H1 = 2023–2025, H2 = 2026 rounds 1–12.
- Strata, first match wins: A1 PIT_NOW; A2 PIT_FUTURE; A3 STAY_OUT; B pit screen (`pit_screen` below); C tyre, energy or code screen (`tyre_screen`) or any TYRE_NEG, TYRE_POS, ENERGY or CODE match; D the rest.

## Allocation and draw (`scripts/make_claims_sample.py`, seed 6211)
- H1, 150 clips: caps A1 40, A2 35, A3 15, B 30, C 15, D 15. A stratum smaller than its cap is taken whole; the unused clips go one at a time, alternately, to B then D.
- H2, 150 clips: min(size, 15) per stratum, the rest in proportion to the remaining stratum sizes (largest remainder, ties in stratum order); the whole of H2 if it holds 150 or fewer.
- Reserve, 50 clips from H1 only: caps A1 17, A2 17, B 16 over the clips left after the main draw; unused clips go round-robin to the others.
- Within each stratum clips are ranked by a seeded uniform draw over rows sorted by `source_id`; the main set takes the lowest ranks and the reserve the next ones, so main plus reserve is a simple random sample of the stratum.
- Clips that cannot be decoded are dropped without replacement and listed (check D1: at most 1).
- Main set shuffled and renamed L001–L300, reserve S001–S050; the mp3 files carry only these names.

## Blinding
- Labelling in `scripts/label_claims_app.py`: audio only, one anonymised clip at a time, with the conventions below. No season, driver, team, race, stratum, transcript or lexicon output is shown. Voices may be recognisable; this cannot be removed.
- The labeller does not open `claims_sample.parquet`, `claims_lexicon.parquet`, the transcripts or the M2 tables until the labels are frozen. The draw prints stratum sizes only.
- Freeze: `scripts/freeze_claims_labels.py` writes the SHA-256 of `data/interim/claims_labels.csv` to `results/claims_label_freeze.json`, committed before any scoring. Scoring stops if the hash differs.

## Labelling conventions (binding)
Label what is said about this car, from the audio only; tick every category that applies.
- PIT_NOW: the car stops at the end of this lap ("box box", "box this lap", "box now", "box for hards", "pit end of this lap"); a bare instruction "box" counts here.
- PIT_FUTURE: a stop for this car stated for a later lap or with no lap given ("box next lap", "we'll box in two laps", "we're going to pit", "prepare to box", "box opposite").
- STAY_OUT: an explicit no-stop or later stop ("stay out", "don't box", "box cancelled", "we're extending").
- TYRE_NEG: a complaint about tyres or grip. TYRE_POS: tyres or grip described as fine.
- ENERGY: battery, deployment, harvesting, clipping, boost, overtake mode, lift and coast, energy.
- CODE: a named plan, strategy or mode whose meaning is not given ("plan B", "strat 5", "mode 7").
- A question is not a claim; a reply that answers it is. Statements about another car are not claims. The last instruction wins ("box box … no, stay out" is STAY_OUT only). Unclear words: label only what is certain. Unintelligible only if most of the clip cannot be made out, and then nothing else is ticked. For each ticked category: said by driver, engineer, both or unclear.

## Reserve rule
If the intelligible main-set labels hold fewer than 20 true PIT_NOW or fewer than 20 true PIT_FUTURE clips, the reserve set is labelled too and both are scored together. The freeze script applies the rule.

## Scoring
- Weights: w = N_h / n_h per labelled clip, N_h the stratum size in the pool, n_h the intelligible labelled clips of that stratum (12 strata = 2 halves × 6). Unintelligible clips are treated as missing at random within their stratum (ASSUMED) and counted separately.
- Precision_c = Σ w·x·y / Σ w·x and recall_c = Σ w·x·y / Σ w·y, x = lexicon flag, y = hand label (stratified ratio estimator; Cochran, 1977, *Sampling Techniques*, ch. 5–6; Särndal, Swensson & Wretman, 1992, *Model Assisted Survey Sampling*, §5.7). Population = the pool, both halves together; per-half estimates reported alongside.
- Known property: the ratio estimator is consistent, but when missed claims are rare and sit in a large, lightly sampled stratum (D), most samples contain none of them and the point estimate of recall is biased upwards. The interval, K4 and the per-stratum counts are reported with every recall for this reason (verified on a synthetic population: weighted totals unbiased, ratio biased upwards).
- Intervals: 90% percentile, 2,000 stratified bootstrap resamples (clips resampled with replacement within each stratum; strata taken whole held fixed), seed 6211 (Efron & Tibshirani, 1993, ch. 6).

## Gate
Point estimates over the whole pool: PIT_NOW recall ≥ 0.85 and precision ≥ 0.80; PIT_FUTURE recall ≥ 0.85 and precision ≥ 0.80; TYRE_NEG recall ≥ 0.70. If any fails, the failure stands; M4 starts only under an amendment committed on its own, and a revised lexicon is v2, judged on a fresh blind sample. A pass whose interval includes the threshold is reported as such.

## Expected values
| ID | Quantity | Bracket |
|---|---|---|
| K1 | Share of labelled clips marked unintelligible (M1 measured 0.18) | 0.10 ≤ x ≤ 0.25 |
| K2 | True PIT_NOW clips, intelligible main set | ≥ 20 |
| K3 | PIT_NOW precision within A1 (unweighted) | ≥ 0.80 |
| K4 | Share of true claims in stratum D (weighted, all categories) | ≤ 0.10 |

## Reporting
Per category: weighted confusion counts, precision and recall with intervals, per half; speaker shares per category; stratum sizes and allocations. Validation graph: weighted confusion matrices per category with precision, recall and the gate lines. Engineering graph: category share per season (from the extract run; ENERGY expected to rise in 2026). Every figure carries the season tag and "broadcast radio sample".

## Lexicon v1

```json
{
 "patterns": {
  "CODE": [
   "\\bplan (?:[a-h]|alpha|bravo|charlie|delta|echo|foxtrot)\\b",
   "\\bstrat(?: mode)? (?:\\d+|[a-h])\\b",
   "\\bstrategy (?:\\d+|[b-h])\\b",
   "\\bmode \\d+\\b",
   "\\b(?:engine|strat|pu|power unit|race) mode\\b"
  ],
  "ENERGY": [
   "\\bbatter(?:y|ies)\\b",
   "\\b(?:super )?clipping\\b",
   "\\bboost\\b",
   "\\bharvest(?:ing|ed)?\\b",
   "\\bdeploy(?:ment|ing|ed)?\\b",
   "\\benergy\\b",
   "\\bovertake (?:mode|button)\\b",
   "\\bsoc\\b",
   "\\bstate of charge\\b",
   "\\bmgu ?k\\b",
   "\\blift(?: and)? coast(?:ing)?\\b",
   "\\bregen(?:eration|erating)?\\b",
   "\\brecharg(?:e|es|ing|ed)\\b",
   "\\bderat(?:e|es|ing|ed)\\b",
   "\\bers\\b",
   "\\bmanual override\\b"
  ],
  "PIT_FUTURE": [
   "(?<!\\bhe )(?<!\\bhes )(?<!\\bshe )(?<!\\bshes )(?<!\\bthey )(?<!\\btheyre )(?<!\\bis )(?<!\\bhas )(?<!\\bhave )(?<!\\bhad )(?<!\\bdont )(?<!\\bnot )(?<!\\bnever )\\b(?:box|pit|boxing|pitting|stop|stopping)(?: on| at)?(?: the)? next lap\\b",
   "(?<!\\bhe )(?<!\\bhes )(?<!\\bshe )(?<!\\bshes )(?<!\\bthey )(?<!\\btheyre )(?<!\\bis )(?<!\\bhas )(?<!\\bhave )(?<!\\bhad )(?<!\\bdont )(?<!\\bnot )(?<!\\bnever )\\b(?:box|pit|boxing|pitting)(?: on| at)? lap \\d+\\b",
   "(?<!\\bhe )(?<!\\bhes )(?<!\\bshe )(?<!\\bshes )(?<!\\bthey )(?<!\\btheyre )(?<!\\bis )(?<!\\bhas )(?<!\\bhave )(?<!\\bhad )(?<!\\bdont )(?<!\\bnot )(?<!\\bnever )\\b(?:box|pit|boxing|pitting) in (?:\\d+|a couple of|a couple|a few)(?: more)? laps?\\b",
   "\\b(?:\\d+|a couple of|a few)(?: more)? laps?(?: and| then| and then)(?: we)? (?:box|pit)\\b",
   "(?<!\\bhe )(?<!\\bhes )(?<!\\bshe )(?<!\\bshes )(?<!\\bthey )(?<!\\btheyre )(?<!\\bis )(?<!\\bhas )(?<!\\bhave )(?<!\\bhad )\\b(?:prepare|ready|standby|stand by|get ready)(?: to| for)?(?: the)? (?:box|pit|stop)\\b",
   "\\bbox opposite\\b",
   "(?<!\\bhe )(?<!\\bhes )(?<!\\bshe )(?<!\\bshes )(?<!\\bthey )(?<!\\btheyre )(?<!\\bis )(?<!\\bhas )(?<!\\bhave )(?<!\\bhad )(?<!\\bdont )(?<!\\bnot )(?<!\\bnever )\\bbox (?:for|onto|on)(?: the)?(?: new)? (?:softs?|mediums?|hards?|inters?|intermediates?|wets?) (?:next lap|on lap \\d+|lap \\d+|in \\d+ laps?)\\b"
  ],
  "PIT_FUTURE_UNLESS_NOW": [
   "(?<!\\bhe )(?<!\\bhes )(?<!\\bshe )(?<!\\bshes )(?<!\\bthey )(?<!\\btheyre )(?<!\\bis )(?<!\\bhas )(?<!\\bhave )(?<!\\bhad )(?<!\\bdont )(?<!\\bnot )(?<!\\bnever )\\b(?:were|we are|we will|well|lets|going to|gonna|plan to|planning to|plan is to) (?:box|pit|boxing|pitting)\\b"
  ],
  "PIT_NOW": [
   "(?<!\\bhe )(?<!\\bhes )(?<!\\bshe )(?<!\\bshes )(?<!\\bthey )(?<!\\btheyre )(?<!\\bis )(?<!\\bhas )(?<!\\bhave )(?<!\\bhad )(?<!\\bdont )(?<!\\bnot )(?<!\\bnever )\\bbox box\\b",
   "(?<!\\bhe )(?<!\\bhes )(?<!\\bshe )(?<!\\bshes )(?<!\\bthey )(?<!\\btheyre )(?<!\\bis )(?<!\\bhas )(?<!\\bhave )(?<!\\bhad )(?<!\\bdont )(?<!\\bnot )(?<!\\bnever )\\b(?:box|pit|boxing|pitting)(?: in)? (?:this lap|right now|now)\\b",
   "(?<!\\bhe )(?<!\\bhes )(?<!\\bshe )(?<!\\bshes )(?<!\\bthey )(?<!\\btheyre )(?<!\\bis )(?<!\\bhas )(?<!\\bhave )(?<!\\bhad )(?<!\\bdont )(?<!\\bnot )(?<!\\bnever )\\b(?:box|pit|boxing|pitting)(?: in)?(?: at)?(?: the)? end of (?:this|the) lap\\b",
   "(?<!\\bhe )(?<!\\bhes )(?<!\\bshe )(?<!\\bshes )(?<!\\bthey )(?<!\\btheyre )(?<!\\bis )(?<!\\bhas )(?<!\\bhave )(?<!\\bhad )(?<!\\bdont )(?<!\\bnot )(?<!\\bnever )\\bbox (?:for|onto|on)(?: the)?(?: new)? (?:softs?|mediums?|hards?|inters?|intermediates?|wets?)\\b(?! (?:next lap|on lap \\d+|lap \\d+|in \\d+ laps?))",
   "(?<!\\bhe )(?<!\\bhes )(?<!\\bshe )(?<!\\bshes )(?<!\\bthey )(?<!\\btheyre )(?<!\\bis )(?<!\\bhas )(?<!\\bhave )(?<!\\bhad )(?<!\\bdont )(?<!\\bnot )(?<!\\bnever )\\bbox (?:and )?confirm\\b",
   "\\bconfirm box\\b",
   "(?<!\\bhe )(?<!\\bhes )(?<!\\bshe )(?<!\\bshes )(?<!\\bthey )(?<!\\btheyre )(?<!\\bis )(?<!\\bhas )(?<!\\bhave )(?<!\\bhad )(?<!\\bdont )(?<!\\bnot )(?<!\\bnever )\\b(?:bucks|fox|books) (?:box|bucks|fox|books)\\b",
   "(?<!\\bhe )(?<!\\bhes )(?<!\\bshe )(?<!\\bshes )(?<!\\bthey )(?<!\\btheyre )(?<!\\bis )(?<!\\bhas )(?<!\\bhave )(?<!\\bhad )(?<!\\bdont )(?<!\\bnot )(?<!\\bnever )\\bbox (?:bucks|fox|books)\\b"
  ],
  "STAY_OUT": [
   "\\bstay(?:ing)? out\\b(?! of)",
   "\\b(?:dont|not|never) (?:box|pit|boxing|pitting|stop|stopping)\\b(?! (?:push|pushing|the car))",
   "\\bno (?:box|pit|stop)\\b(?! box)",
   "\\b(?:box|the stop|pit stop)(?: is)? (?:cancelled|canceled|aborted|off)\\b",
   "\\b(?:cancel|abort)(?: the)? (?:box|stop|pit stop)\\b",
   "\\bextend(?:ing)?(?: the| this| your)? stint\\b",
   "\\b(?:were|we are|we will|well) extend(?:ing)?\\b"
  ],
  "TYRE_NEG": [
   "\\b(?:tyres?|rears|fronts|rubber|(?:front|rear) (?:left|right)|rear(?! wing)|softs?|mediums?|hards?|inters?)\\b(?: \\w+){0,3} (?<!\\bnot )(?<!\\bnot too )(?<!\\bnot that )(?:gone|dead|finished|destroyed|shot|cooked|overheating|overheated|graining|grained|blistering|blistered|degrading|falling off|dropping off|dropped off|fell off|struggling|wearing|worn|bad|terrible|awful|poor|dying|melting|too hot|hot(?! lap)|cold|not working|not great|not good|no good|are done|is done)\\b",
   "\\b(?:struggling|losing|killing|destroying|cooking|overheating|no grip|zero grip|graining)(?: with| on)?(?: the| my| these| those)? (?:tyres?|rears|fronts|rubber|(?:front|rear) (?:left|right)|rear(?! wing)|softs?|mediums?|hards?|inters?)\\b",
   "\\b(?:no|zero|lost|losing)(?: the)? (?:grip|traction)\\b",
   "\\b(?:no|zero) (?:rears|fronts|rear(?! wing)|front end|front grip|rear grip)\\b",
   "\\blosing(?: the)? front(?: end)?\\b",
   "\\bgrain(?:ing|ed)\\b",
   "\\bblister(?:s|ing|ed)?\\b",
   "\\bflat spot(?:s|ted)?\\b",
   "\\b(?:deg|degradation) is (?:high|bad|big|massive|huge)\\b",
   "\\bhigh deg(?:radation)?\\b",
   "\\bcliff\\b"
  ],
  "TYRE_POS": [
   "\\b(?:tyres?|rears|fronts|rubber|(?:front|rear) (?:left|right)|rear(?! wing)|softs?|mediums?|hards?|inters?)\\b(?: \\w+){0,3} (?<!\\bnot )(?<!\\bno )(?:good|fine|great|alright|all right|decent|mega|strong|holding up|holding on|still good|not bad|not too bad|plenty left|feel good|feeling good|in good shape)\\b",
   "\\b(?:tyres?|rears|fronts|rubber|(?:front|rear) (?:left|right)|rear(?! wing)|softs?|mediums?|hards?|inters?) (?:are|is|feel|feels|feeling|look|looks|still)(?: still)? okay\\b",
   "\\bcan (?:go (?:longer|long|further|to the end)|run (?:longer|long|further|to the end)|extend)\\b",
   "\\bgrip is (?:good|okay|fine|great|decent)\\b",
   "\\b(?:good|plenty of) grip\\b",
   "\\b(?:happy|good|fine|okay)(?: with| on)(?: the| my| these)? (?:tyres?|rears|fronts|rubber|(?:front|rear) (?:left|right)|rear(?! wing)|softs?|mediums?|hards?|inters?)\\b"
  ]
 },
 "pit_screen": "\\b(?:box(?:es|ing|ed)?|bucks|fox|books|pit(?:s|ting|ted)?|stop(?:s|ping)?|stay(?:ing)? out|plan|extend(?:ing|ed)?|this lap|next lap|in lap|inlap|undercut|overcut|cover(?:ing)?|window)\\b",
 "tyre_screen": "\\b(?:tyres?|rears?|fronts?|front end|rubber|grip|traction|deg|degradation|grain(?:ing|ed)?|blister\\w*|softs?|mediums?|hards?|inters?|intermediates?|wets?|slid(?:e|ing)|understeer|oversteer|balance|batter(?:y|ies)|energy|clipp\\w*|boost|harvest\\w*|deploy\\w*|ers|mgu|lift|coast\\w*|regen\\w*|recharg\\w*|derat\\w*|mode|strat\\w*|overtake)\\b",
 "version": "v1"
}
```

SHA-256 of `json.dumps(spec, sort_keys=True)` (`rcl.lexicon.spec_sha256`): `db95979e1341123ec69266bbb01a234216ed08622b67131490969cc5fd75b574`
