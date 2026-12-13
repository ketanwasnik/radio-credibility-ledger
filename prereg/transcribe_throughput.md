# Pre-registration: transcription throughput test

## Scope
- Clip set: one row per distinct clip in `data/interim/clips_all.parquet` (rows with `dup_of` empty). 2026 clips are limited to rounds 1–12; the script stops if any 2026 row has no round or a round above 12.
- Sample: 200 clips, simple random, seed 7193, drawn after sorting on `source_id`. Audio: embedded mp3 bytes from the Hugging Face revision recorded in `results/ingest_coverage.json`; OpenF1 `recording_url` for the rest.
- 2026 audio probe: 5 further 2026 clips (seed 7193, excluding the sample), fetched and decoded only.
- Hardware: MacBook Neo, Apple A18 Pro (2 performance + 4 efficiency cores), 8 GB unified memory, CPU only.

## Fixed settings
faster-whisper `small`, `device="cpu"`, `compute_type="int8"`, `language="en"`, `task="transcribe"`, `beam_size=5`, `temperature=0.0`, `condition_on_previous_text=False`, `without_timestamps=True`, `vad_filter=False`, `num_workers=1`. Every other option at the library default. Audio decoded to 16 kHz mono with PyAV, by the same steps as `faster_whisper.decode_audio`.

## Procedure
1. Thread sweep: for `cpu_threads` = 2, 4 and 6, load the model, transcribe 2 warm-up clips, then time 30 sample clips (the same clips each time).
2. Thread choice: the fewest threads whose rate is within 5 % of the best rate.
3. Main run: reload at the chosen thread count, 2 warm-up clips, then time every decoded sample clip. Model loading and warm-up are not timed; audio fetch and decode are timed separately.

## Derivation

**Cost structure.** Whisper pads every segment to a 30 s window before the encoder (Radford et al., 2022). A clip shorter than 30 s therefore pays the full encoder cost, and only the decoder cost scales with what is said.

Operation count for Whisper `small` (d = 768, 12 encoder and 12 decoder layers, 1,500 encoder frames, vocabulary 51,865):
- Encoder per window: linear layers 2·12·12d²·1500 = 254.8 GFLOP, self-attention 12·4·1500²·768 = 82.9 GFLOP, convolution stem 6.4 GFLOP: 344.2 GFLOP.
- Cross-attention keys and values, once per window: 12·2·2d²·1500 = 42.5 GFLOP.
- Fixed cost per window F_fix = 386.6 GFLOP (DERIVED).
- Decoder per generated token, 5 beams: layers 2·12·14d², output projection 2·768·51,865, cross-attention over 1,500 frames: 1.666 GFLOP per step (DERIVED).
- Dense 30 s of speech: ~100 tokens (ASSUMED: 2.5 words/s, 1.3 tokens/word), so 166.6 GFLOP of decoding.

Decoder matrix products have 5 rows (one per beam), so they run far below encoder efficiency. Ratio of decoder to encoder efficiency η = 0.2 to 0.5, central 1/3 (ASSUMED). The fixed share of a dense window's time is s_fix = F_fix / (F_fix + 166.6/η) = 0.317 to 0.537, central 0.436.

A radio clip decodes a fraction g of a dense window's tokens. g = 0.15 to 0.40, central 0.25 (ASSUMED: median clip 4 to 12 s). The clip's time relative to a dense window is f = s_fix + (1 − s_fix)·g = 0.419 to 0.722, central 0.577.

**Reference.** faster-whisper README, `small` int8 on CPU, beam 5, Intel i7-12700K with 8 threads: 13 min of audio in 1 min 42 s (PUBLIC). One dense window costs c_ref = 102/780 · 30 = 3.92 s.

**Hardware factor.** h = (A18 Pro, 6 threads) / (i7-12700K, 8 threads) on CTranslate2 int8 (ASSUMED), with:
- per performance core, A18 Pro / Golden Cove int8 rate 0.7 to 1.2 (128-bit NEON dot products against 256-bit AVX-VNNI at a lower clock);
- efficiency core = 0.25 to 0.35 of a performance core;
- 6 threads worth 1.8 (every thread held to efficiency-core speed by an even work split) to 3.2 (ideal) performance-core equivalents.

This gives h = 0.7·1.8/8 = 0.16 to 1.2·3.2/8 = 0.48, widened to 0.55 because the bandwidth-bound decoder scales with memory bandwidth, not core count. Central h = 0.30. Sustained-load throttling is not characterised and sits inside the low end.

**Per-clip time** t = f · c_ref / h = 2.99 s (fast end) to 17.7 s (slow end), central 7.55 s. Throughput 60/t = 3.4 to 20.1 clips/min, central 7.9.

**Fixed-cost share.** The fitted intercept of t = a + b·n_tokens over single-window clips, divided by the median single-window clip time, should be s_fix / (s_fix + (1 − s_fix)·g):
- model range 0.54 to 0.89, central 0.76;
- widened to 0.50 to 0.92 for per-call overhead (log-Mel features of the padded window, prompt tokens) that the operation count leaves out.

This check mostly does not depend on the hardware factor, so it tests the cost model itself.

**Thread scaling.** Rate at 6 threads / rate at 2 threads (2 threads assumed on the performance cores):
- ideal (2 + 4e)/2 = 1.50 to 1.70;
- held to efficiency-core speed, 6e/2 = 0.75 to 1.05, for e = 0.25 to 0.35.

**Peak memory.** The faster-whisper README reports 995 MB (Xeon 6226R) and 1,477 MB (i7-12700K) peak for the whole process on `small` int8 on CPU. That figure includes about 50 MB of decoded 13-min audio. Add about 0.15 to 0.5 GB for pandas, pyarrow, the clip table and 200 decoded clips, plus up to 1 GB for one Hugging Face row group's audio held while the requested clips are extracted (row-group size not known in advance). That gives 1.1 to 3.0 GB, with the lower edge set to 0.8 GB because macOS memory compression lowers resident size. Measured as `ru_maxrss` at the end of the run.

**Full-run projection, reported only.** About 15,000 distinct clips at the central rate take about 31 h (range 12 to 74 h).

## Checks
| ID | Check | Bracket |
|---|---|---|
| P1 | Main-run throughput, clips per minute of transcription wall time | 3.4 ≤ x ≤ 20.1 |
| P2 | Fitted fixed cost a / median single-window clip time | 0.50 ≤ x ≤ 0.92 |
| P3 | Peak resident memory of the process (GB) | 0.8 ≤ x ≤ 3.0 |
| P4 | Sweep rate at 6 threads / rate at 2 threads | 0.75 ≤ x ≤ 1.70 |
| P5 | Share of transcribed sample clips longer than 30 s (ASSUMED: radio calls are short) | ≤ 0.05 |
| P6 | Sample clips fetched but not decodable | ≤ 1 |
| P7 | 2026 probe clips whose audio cannot be fetched | = 0 |
| P8 | Share of transcribed sample clips with empty text (ASSUMED) | ≤ 0.10 |

Memory gate, separate from P3: peak resident memory ≤ 6.0 GB.
