# Pre-registration: full transcription run

## Scope
- Every distinct clip in `data/interim/clips_all.parquet` (rows with `dup_of` empty): 15,199 clips. 2026 is limited to rounds 1–12; the script stops if any 2026 row has no round or a round above 12.
- Transcriber: faster-whisper `small` with exactly the settings of the throughput and accuracy tests, at the thread count chosen in the throughput test. The script refuses to start unless `small` has passed the accuracy gate.
- Audio: Hugging Face clips streamed one row group at a time from the revision recorded in `results/ingest_coverage.json`; OpenF1 clips from `recording_url` through the local cache.
- Checkpoints: one part file per Hugging Face row group (about 630 clips) and per 200 OpenF1 clips. A restart skips every clip already in a part; at most one part's work is lost.
- Output: `data/interim/transcripts_small.parquet` (local only) and the SHA-256 of its columns source_id, ok, text and n_tokens (rows sorted by source_id). Later steps must reproduce this hash.


## Checks
| ID | Check | Bracket |
|---|---|---|
| F1 | Total transcription time, sum over clips (h) | 6.3 ≤ x ≤ 10.5 |
| F2 | Share of clips that fail to decode | ≤ 0.015 |
| F3 | OpenF1 clips whose audio cannot be fetched | = 0 |
| F4 | Share of transcribed clips with empty text | ≤ 0.03 |
| F5 | Peak resident memory of the final session (GB) | ≤ 3.0 |
| F6 | Last-quarter rate / first-quarter rate | ≥ 0.80 |
| F7 | Distinct clips with no row in the output | = 0 |
