# Pre-registration: transcription accuracy against blind hand transcripts

## Scope
- Pool: one row per distinct clip in `data/interim/clips_all.parquet`, 2026 limited to rounds 1–12, excluding the 200 clips of the throughput test (their model transcripts exist).
- Main set: 100 clips, equal allocation over the 8 seasons (2018–2021, 2023–2026); the remainder of 100/8 goes to seasons chosen at random. Within a season, clips are taken round-robin over drivers in random order, so no driver gives a second clip before every driver in that season has given one. Seed 4027.
- Reserve set: 50 clips drawn the same way from what is left, used only under the keyword rule below.
- Clips that cannot be decoded are dropped without replacement and listed.
- Both sets are shuffled (seed 4027) and renamed W001–W100 and R001–R050; the mp3 files carry only these names.

## Blinding
- Hand transcription is done in `scripts/label_wer_app.py`, which plays one anonymised clip at a time and shows nothing else: no season, driver, team, race, Hugging Face transcript, model transcript or later events.
- The transcriber does not open `data/interim/wer_sample.parquet`, the Hugging Face transcriptions or any model output until the hand transcripts are frozen.
- Freeze: `scripts/freeze_wer_hand.py` writes the SHA-256 of `data/interim/wer_hand.csv` to `results/wer_hand_freeze.json`. That file is committed before any model transcript of these clips is made. The scoring script refuses to run if the hash differs.

## Transcription conventions
Every word heard, in order; British spelling; contractions as spoken; numbers as digits (25, 1.5, P2, lap 30); names as best heard; fillers (um, uh, er) left out; a word that cannot be made out is written [inaudible]; a clip is ticked unintelligible only if most of it cannot be made out. Unlimited replays; nothing looked up.

## Scoring
- Normalisation, applied identically to both texts: lower case; [inaudible] removed; hyphens and slashes to spaces; apostrophes removed; other punctuation removed except a point between digits; fillers removed; tires/tire to tyres/tyre and ok to okay; number words 0–99 to digits; "p 2" to "p2".
- WER = (substitutions + deletions + insertions) / reference words, summed over clips (corpus WER), from the minimum-edit word alignment (Levenshtein, 1966, Soviet Physics Doklady 10:707).
- Strategy keywords, matched on normalised text: box (box, boxing, boxed), plan, tyres (tyre, tyres), battery (battery, batteries), stay out (stay out, staying out).
- Keyword recall = Σ over clips and keywords of min(model count, hand count) / Σ hand count. Precision uses the model count as denominator.
- Unintelligible clips are excluded from WER and keyword scores and counted separately.
- Intervals: 90 % Wilson interval for recall (Wilson, 1927, JASA 22:209); 90 % percentile bootstrap over clips for WER, 2,000 resamples, seed 4027.
- Model and settings: exactly those of the throughput test (faster-whisper `small`, int8, CPU, English, temperature 0, beam 5, no timestamps, no VAD), at the thread count chosen there.

## Keyword rule (fixed before the draw)
If the main set holds fewer than 30 keyword occurrences in the hand transcripts (unintelligible clips excluded), the reserve set is hand-transcribed too and both sets are scored together. The freeze script applies the rule; the transcriber sees only the total count it prints.

## Expected values
- Keyword occurrences per clip (ASSUMED): box 0.12, tyres 0.08, plan 0.04, battery 0.02, stay out 0.02, about 0.28 per clip, so about 27 in 97 usable main clips. Bracket 20 to 60.
- Corpus WER: 0.15 to 0.35. Broadcast radio is band-limited, compressed, and recorded over engine and wind noise, far from the read-speech conditions of the published Whisper `small` English results.
- Unintelligible share (ASSUMED): at most 0.15.

## Checks
| ID | Check | Bracket |
|---|---|---|
| A1 | Pooled keyword recall, all scored clips (gate) | ≥ 0.90 |
| A2 | Corpus WER, all scored clips | 0.15 ≤ x ≤ 0.35 |
| A3 | Keyword occurrences in the main-set hand transcripts | 20 ≤ x ≤ 60 |
| A4 | Share of transcribed clips marked unintelligible | ≤ 0.15 |
