# Pre-registration: 2026 radio coverage feasibility gate


## 2026 data before the model freeze
Only 2026 rounds 1–12 are counted, plotted or summarised. Rounds 13 to the end of the season are not opened until the first model version is frozen. The 2026 coverage heatmap therefore shows rounds 1–12 only.

## Gate
G1. m_hist = median number of OpenF1 race clips per race over 2023–2025. m_2026 = the same median over 2026 rounds 1–12. Both use raw OpenF1 clips inside the session window (no de-duplication, same source in both periods).

PASS if m_2026 ≥ 0.25 × m_hist.

| Constant | Value | Tag | Sensitivity |
|---|---|---|---|
| Coverage ratio threshold | 0.25 | ASSUMED | ratio also reported against 0.15 and 0.50 |

Reasoning: the standard error of a per-race estimate scales as 1/sqrt(n), so at a quarter of historical volume per-race uncertainty doubles. Doubling is taken as the limit.

## Action on FAIL (fixed now)
The headline pit-hazard comparison moves to a historical hold-out: train on 2018–2024, test on the 2025 season, frozen and evaluated once. The 2026 test-round comparison is still run and reported, labelled underpowered.

## Reported, not gated
Clips per team per 2026 round (rounds 1–12); number of 2026 rounds 1–12 with zero clips.
