# Deviations from pre-registration

## Full metadata ingest: pre-registration committed after the run
## Full metadata ingest: S3 matching computation corrected
## Full metadata ingest: S5 failure stands
S5 = 0.922 against a bracket of at least 0.95. Of 967 out-of-window clips, the median lies 37.5 min before the race start (interquartile range 44 to 32 min before); the latest lies 50 min after the session end.
## Folder correction
## Transcription throughput: P1 failure stands
## Lap alignment: gate failed on sample size
L3n = 28 immediate box calls with a lap, against a minimum of 50; the gate fails and M3 does not start. L1 = 0.997 and L1b = 0.991 confirm that `pit.lap_number` is the in-lap and `pit.date` the pit-lane entry. L3 = 0.821 (23 of 28; 90% Wilson 0.68 to 0.91).
## Lap alignment: L4 failure stands
Median lag 93.4 s against a bracket of −30 to 90 s.
## Lap alignment: period interval not usable
The 90% interval of the period difference runs from −2,569 to 125 s. The lag sample holds a value below −2,500 s, most likely a pit entry under red flag, and the 2025–2026 period holds few races.
## Lap alignment: correction to the gate entry above
The gate entry above predates the amendment `amendment_lag_gate.md`, which supersedes two of its statements. L1b confirms neither pit-lane entry nor exit for `pit.date`: its window ran to the out-lap start plus `lane_duration`, so it passes under both meanings. The measured timing places `pit.date` late in the pit lane, and entry is taken as `pit.date − lane_duration`. M3 starts under that amendment although the gate failed.
# Deviations from pre-registration

## Full metadata ingest: pre-registration committed after the run
## Full metadata ingest: S3 matching computation corrected
## Full metadata ingest: S5 failure stands
S5 = 0.922 against a bracket of at least 0.95. Of 967 out-of-window clips, the median lies 37.5 min before the race start (interquartile range 44 to 32 min before); the latest lies 50 min after the session end.
## Folder correction
## Transcription throughput: P1 failure stands
## Lap alignment: gate failed on sample size
L3n = 28 immediate box calls with a lap, against a minimum of 50; the gate fails and M3 does not start. L1 = 0.997 and L1b = 0.991 confirm that `pit.lap_number` is the in-lap and `pit.date` the pit-lane entry. L3 = 0.821 (23 of 28; 90% Wilson 0.68 to 0.91).
## Lap alignment: L4 failure stands
Median lag 93.4 s against a bracket of −30 to 90 s.
## Lap alignment: period interval not usable
The 90% interval of the period difference runs from −2,569 to 125 s. The lag sample holds a value below −2,500 s, most likely a pit entry under red flag, and the 2025–2026 period holds few races.
## Lap alignment: correction to the gate entry above
The gate entry above predates the amendment `amendment_lag_gate.md`, which supersedes two of its statements. L1b confirms neither pit-lane entry nor exit for `pit.date`: its window ran to the out-lap start plus `lane_duration`, so it passes under both meanings. The measured timing places `pit.date` late in the pit lane, and entry is taken as `pit.date − lane_duration`. M3 starts under that amendment although the gate failed.
## Claim extraction: X2 failure stands
13 PIT_FUTURE clips in the message pool against a bracket of 15 to 70. The bracket assumed that a fifth to a half of the any-box messages that are not immediate calls announce a later stop. The lexicon is not changed. True PIT_FUTURE clips cannot reach 20 in the main labelling set, so the reserve set is expected to be labelled, and the PIT_FUTURE gate will rest on fewer than 20 positives.
## Claim extraction: X4 failure stands
TYRE_NEG share 0.018 against a bracket of 0.02 to 0.08. TYRE_POS fires about as often as TYRE_NEG (111 against 110 clips), which suggests false TYRE_POS matches; TYRE_POS precision is expected to be low in the labelled sample. The lexicon is not changed.
## Claim extraction: X5 failure stands
ENERGY share in 2026 rounds 1 to 12 is 1.04 times the 2023 to 2025 share (3 of 225 clips against 1.3%), against a bracket of at least 2. With 3 clips the check had little power (90% Poisson interval of the ratio about 0.3 to 2.7). Energy talk in aired 2026 radio did not rise measurably; what is aired is the broadcaster's choice.
## Claim labels: convention review after labelling
After all 350 clips were labelled and before the freeze, each label was checked against the written conventions in `claims_label.md`. Labels that departed from a convention were corrected: L052, L171, L172, L276, L291. No convention was changed. The review was not blind to the first-pass labels. The corrected labels are the ones frozen by hash in `results/claims_label_freeze.json`.
## Deviation log: duplicated block
Commit `90878e4` pasted the log a second time: the entries under the second "Deviations from pre-registration" heading repeat those above it word for word. The log is append-only, so the duplicate stays in place. Four entries (full ingest pre-registration committed after the run; S3 matching computation corrected; folder correction; P1 failure stands) have carried a heading only since they were first committed.
## Claim scoring: figure crash before any output
The first run of `scripts/score_claims.py` stopped while drawing the validation figure: a point estimate lay outside its 90% percentile interval, giving a negative error-bar length. The figure is drawn before any result is written or printed, so no estimate was seen and no file was written. The drawing now clips the bar at the point estimate, and the results flag every estimate that lies outside its interval. Estimators, intervals, brackets and the gate are unchanged. This entry was committed after the scoring run: the first commit attempt held no change to this file.
