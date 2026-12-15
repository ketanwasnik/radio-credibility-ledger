# Pre-registration: lap alignment and message-to-pit lag

## Scope
- Messages: rows of `data/interim/transcripts_medium.parquet` with `ok` and `in_window` true, season 2023 or later and a session key, joined to `data/interim/clips_all.parquet` on `source_id` for the message time. The script stops if the table hash over `source_id, ok, text, n_tokens` is not `af2df60aeb719aa8b3de7af5906d3470637c3833e957c81e8f36e5f713f03997`, or if any 2026 row has no round or a round above 12.
- Lap and pit data: OpenF1 `laps` and `pit` for the race sessions of 2023, 2024, 2025 and 2026 rounds 1–12 only, through the local cache. No later 2026 session is requested.
- Message lap: the lap L with start(L) ≤ t_msg < start(L+1) for the same session and driver. The last lap before a gap or the final lap ends at start + `lap_duration`. A message outside every lap (formation lap, after the flag, after retirement) has no lap.
- Pit entry lap: `pit.lap_number`; pit time: `pit.date`.
- Immediate box call: normalised `medium` text matching `\bbox box\b|\bbox (?:this lap|now)\b`. Any-box message: text matching `\bbox(?:ing|ed)?\b`. Normalisation as in the accuracy test.
- For each lapped message, the nearest pit entry of the same driver in the same session, nearest in laps and then in time: Δlap = pit lap − message lap. A message with no pit entry for that driver in that race counts as outside every tolerance.
- Lag sample: immediate calls followed by a pit entry on the message lap or up to 3 laps later; lag = `pit.date` − message time, in seconds, using the first such pit entry.

## Checks
| ID | Check | Bracket |
|---|---|---|
| L1 | Share of pit entries whose lap pit lap + 1 exists and has `is_pit_out_lap` true | ≥ 0.90 |
| L1b | Share of those pit entries with `pit.date` between the start of the pit lap and the start of the next lap plus `lane_duration` | ≥ 0.90 |
| L2 | Share of messages that receive a lap | 0.70 ≤ x ≤ 0.97 |
| L3n | Immediate calls with a lap | 50 ≤ n ≤ 600 |
| L3 | Share of immediate calls with \|Δlap\| ≤ 1 | ≥ 0.80 |
| L4 | Median lag of the lag sample (s) | −30 ≤ x ≤ 90 |
| L5 | Share of calls inside the ±1 lap tolerance whose pit entry precedes the message | ≤ 0.25 |
| L6 | Share of any-box messages with \|Δlap\| ≤ 1 | 0.40 ≤ x ≤ 0.90 |

## Gate
L1, L3n and L3 must all pass. If any fails, M3 does not start: the cause is investigated and a correction goes in an amendment file before any rerun. L1b, L2, L4, L5 and L6 are reported as they come out; a failure is logged as a deviation and does not stop the module.

## Period rule
Lag difference median(2025–2026) − median(2023–2024) with a 90% percentile interval from 2,000 bootstrap resamples of races within each period, seed 5281. If the interval excludes 0, M4 uses a separate lead per period; otherwise one pooled lead.

## Reporting
L3 with its 90% Wilson interval; Δlap counts; lag median and interquartile range overall and per season; the share of calls with Δlap of 0 or +1. Validation graph: lag histogram with the L4 bracket. Engineering graph: lag by season with n and the ±1 lap share. Every figure carries the season tag and "broadcast radio sample".
