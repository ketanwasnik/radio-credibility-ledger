# Pre-registration amendment: timing source

## Single-race ingest (2025 Abu Dhabi Grand Prix)
C1, C2, C3, C4a, C4b, C6, C8a and C8b keep their definitions and brackets. Changes:

| ID | Check | Bracket |
|---|---|---|
| C5 | Clips whose driver number is not in the OpenF1 driver list for the race session (either source) | = 0 |
| C7 | Median over drivers of (OpenF1 lap-1 date_start − OpenF1 race date_start); FAIL if fewer than 10 drivers have a lap-1 date_start | −5 min ≤ x ≤ +10 min |

C8b ranks teams by OpenF1 session_result position. The round number is derived as the order of the season's non-cancelled race sessions by start time.

| Constant | Value | Tag | Sensitivity |
|---|---|---|---|
| Minimum drivers with a lap-1 date_start | 10 | ASSUMED | count reported |

## Coverage gate
Definition and threshold unchanged. Fallback on FAIL becomes: train on 2023–2024, test on the 2025 season, frozen and evaluated once.

## Consequence recorded now
Historical modelling data (credibility prior, driver profiles, pit-hazard training) covers 2023–2025 plus 2026 rounds 1–12. Hugging Face clips from 2018–2022 are used only where no lap timing is needed: transcription accuracy, lexicon development and hand labelling.
