# Pre-registration: single-race ingest, 2025 Abu Dhabi Grand Prix (race)

## Constants
| Name | Value | Tag | Sensitivity |
|---|---|---|---|
| Duplicate tolerance | 5 s | ASSUMED | 2 s, 10 s |
| Session window | start − 15 min to end + 30 min | ASSUMED | ± 0 min / + 60 min end pad |

## Checks (each PASS/FAIL)
| ID | Check | Bracket |
|---|---|---|
| C1 | Hugging Face clips for this race | 50 ≤ n ≤ 150 |
| C2 | OpenF1 clips for this race session | 50 ≤ n ≤ 150 |
| C3 | Count ratio n_HF / n_OpenF1 | 0.80 ≤ r ≤ 1.25 |
| C4a | Share of HF clips with an OpenF1 clip, same driver number, within tolerance | ≥ 0.80 |
| C4b | Median absolute time offset of matched pairs | ≤ 1.0 s |
| C5 | Clips whose driver number is not in the race results (either source) | = 0 |
| C6 | Share of clips inside the session window (each source) | ≥ 0.95 |
| C7 | Median over drivers of (lap-1 LapStartDate − OpenF1 race date_start) | −5 min ≤ x ≤ +10 min (UTC time base; local time would give about +240 min) |
| C8a | Teams with at least one clip | = 10 |
| C8b | Share of merged clips from the four teams with the best-classified car in this race | > 0.40 |

## Provenance recorded with the results
Hugging Face dataset revision, OpenF1 query timestamp, FastF1 version.
