# Pre-registration: full metadata ingest and coverage

## Scope
- Hugging Face: every clip, 2018–2025, metadata only.
- OpenF1: race sessions 2023–2025, and 2026 rounds 1–12 only. No 2026 round from 13 onward is requested.
- Round = order of the season's held (non-cancelled) race sessions by start time.
- Hugging Face races from 2018–2022 have no session timing source. They are counted (S1) but not matched, window-checked or team-checked.

## Constants
| Name | Value | Tag | Sensitivity |
|---|---|---|---|
| Duplicate tolerance | 5 s | ASSUMED | single-race run: identical share at 2 s and 10 s |
| Session window | start − 15 min to end + 30 min | ASSUMED | times of out-of-window clips reported |

## Checks
| ID | Check | Bracket |
|---|---|---|
| S1 | Median Hugging Face clips per race, all races 2018–2025 | 50 ≤ x ≤ 150 |
| S2 | Share of session-matched Hugging Face clips (2023–2025) with an OpenF1 clip from the same driver and session within the tolerance | ≥ 0.80 |
| S3 | Hugging Face races 2023–2025 not matched to exactly one OpenF1 race session | = 0 |
| S4 | Clips in timed races (both sources) whose driver number is not in that session's OpenF1 driver list | = 0 |
| S5 | Share of clips in timed races (both sources) inside the session window | ≥ 0.95 |

Coverage gate G1 as in coverage_gate.md and its amendment. Clarification: a race session with no clips counts as 0 in both medians.

## Reported, not checked
Median clips per race by season and source; median teams heard per race by season; number of 2026 rounds 1–12 with zero clips; times of out-of-window clips; per-session table; clips per team per 2026 round 1–12.
