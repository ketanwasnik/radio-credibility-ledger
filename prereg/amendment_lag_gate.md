# Amendment: lap alignment gate outcome and the immediate-call window

## Measured in the first run
- The gate failed on L3n: 28 immediate box calls with a lap, against a minimum of 50. L4 failed: median forward lag 93.4 s against −30 to 90 s. Both failures stand. The first-run results are kept as `results/align_lag_first_run.json`.
- Immediate calls are rare in the aired sample: 36 of 6,144 in-window messages (125 contain any form of "box"). A wider wording would add about 8, which is not enough and would tune the sample to the threshold. The minimum of 50 is not lowered.
- `pit.date` is not the pit-lane entry. It lies after the out-lap start in 99.8% of stops, by a median of 20.3 s (5th to 95th percentile 0.8 to 40.1 s). The median `lane_duration` is 23.5 s. The record time lies late in the pit-lane passage, consistent with pit exit. Pit-lane entry time is therefore taken as `pit.date − lane_duration` (DERIVED); a stop without `lane_duration` has no entry time.
- L1b could not separate entry from exit, because its window ran to the out-lap start plus `lane_duration`. It confirms neither.
- Lap offsets of the 28 calls (pit lap − message lap): −1: 15, 0: 6, +1: 2, −2 or +2: 2, no stop: 3. The 15 calls at −1 are stamped a median 7.1 s before `pit.date`, which places them after pit-lane entry. A box call is spoken before entry, so message times lag the speech for these calls. The size of the lag is not identified; only a lower bound is.

## Decisions
1. M3 starts although the gate did not pass. The timing chain rests on pit and lap data independent of radio: L1 = 0.997 over every stop with an out-lap. The call-based share L3 = 0.821 (90% Wilson 0.68 to 0.91) is consistent with the 0.80 threshold but cannot confirm it. Every later result that uses immediate-call timing states that it rests on 28 calls.
2. M4 immediate-call window: a stop whose pit lap lies within L−1 … L+1 of the message lap, replacing L … L+1. Sensitivity: L … L+1 and L−1 … L+2.
3. M4 future-stop window: a stop within L … L+k, replacing L+1 … L+k, so that a stop on the message lap is not counted against a call stamped late. k = 3 as registered; sensitivity k = 2 and 5 as registered.
4. Message times are not shifted. The lag between speech and message time is reported as a lower bound and not removed.
5. Lag reporting: the forward lag of the original registration is still reported. Added: the signed lag to pit-lane entry, entry time − message time, over calls with |Δlap| ≤ 1, and its share below zero. Both are descriptive and carry no bracket.
6. The period rule is not applied: 2025–2026 holds 9 calls. One pooled description is reported.
7. Known consequence, not a change: the M5 expectation that immediate-call credibility exceeds 0.95 for every team is unlikely to hold, since 23 of 28 calls lie within ±1 lap here. The M5 expectation stands as registered.
