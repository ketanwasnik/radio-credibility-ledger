# Amendment: claim scoring, definitions left open by the pre-registration

Committed on its own, after the label freeze (`results/claims_label_freeze.json`, labels SHA-256 `a2b5bac4ee722fff3595d15c5926aad1ac786088db4933fb2fb6a447ab04da8a`) and before any scoring. No bracket, threshold, weight or estimator in `claims_label.md` is changed. Each item below fixes a choice that file leaves open.

## Scored set and strata
- The scored set is the one named in the freeze file: main plus reserve (the reserve rule triggered, PIT_FUTURE 17 in the main set). Main and reserve clips of a stratum together form one simple random sample of it, so n_h counts both.
- A stratum is a census when the clips drawn into the scored set equal its pool size: H1 A1 (40 + 1 of 41), H1 A2, H2 A1, H2 A2, H2 A3. Census strata are held fixed in the bootstrap, including when some of their clips are unintelligible (their weight N_h / n_h still corrects the point estimate).
- A stratum with no intelligible clip is dropped and listed.

## Expected values
- K1 is computed over all scored clips (main plus reserve). The main-set share is reported alongside. From the freeze record, K1 = 20 / 350 = 0.057, below the bracket 0.10 to 0.25: K1 is expected to fail, and the failure stands.
- K3 is the unweighted share of intelligible A1 clips, both halves, labelled PIT_NOW (every A1 clip is a lexicon PIT_NOW by construction).
- K4 counts clip-category claims: the weighted sum over clips in D of the number of categories labelled true, divided by the same sum over all clips.

## Intervals
- The bootstrap uses seed 6211 for every call (each category, pool and each half), so the resamples are the same across categories.

## Diagnostic, not used for the gate
- Unintelligible clips whose `medium` transcript is empty after normalisation are taken as clips with no speech. A sensitivity treats them as intelligible clips with no claim and reports the gated precision and recall point estimates. The gate is judged on the pre-registered treatment only.
- Speaker shares: unweighted counts of the labeller's speaker field (driver, engineer, both, unclear) per category, over intelligible scored clips.

## Run
`scripts/score_claims.py`, run once. It stops if `results/claims_score.json` exists, or if the label, transcript, claims-table or lexicon hashes differ, or if the pit-claim counts differ from the freeze record. Outputs: `results/claims_score.json`, `figures/claims_score_confusion.png` (validation), `data/interim/claims_scored.parquet` (local only).
