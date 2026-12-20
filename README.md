# Radio Credibility Ledger

Can you predict a rival's pit stop by listening to their team radio?

Every F1 team can legally listen to its rivals' radio, and the way teams do it is changing fast. In 2021 Mercedes had around ten student volunteers at its factory transcribing rival radio by ear (TechRound). For 2026 Aston Martin runs an AI system that transcribes and sorts 22 rival channels within about five seconds of each message (CoreWeave).

Hearing everything is only half the problem, because not everything said is meant to be true. McLaren CEO Zak Brown has described drivers giving deliberately wrong answers about their tyres on cue, and the team checking tyre condition from images with AI rather than trusting what is said (GPFans).

I don't have live channels, tyre images or a team's computing power. This project uses only free public data, the radio the broadcaster airs (a few dozen clips per race), to test how much it tells you: what it says, how often it turns out to be true, and whether it helps predict the next stop. I expected it wouldn't go far, with so few messages aired, but I wanted to measure how far rather than assume it.

Short answer: not much, and not in a way you can use. On the 2026 races the model had never seen (rounds 13 to 23), adding radio made pit-stop predictions slightly worse than a model that only knows tyre age, compound, gaps and race status. The reason is explained below.

All results are about radio that was aired on the broadcast, with the public feed's timestamps. That is the broadcaster's selection, a small and uneven part of what teams say and hear live.

---

## The question, in three parts

1. **Lead time.** When a driver or engineer says something like "box this lap", how soon does a stop follow?
2. **Credibility.** How often is a radio claim backed up by what happens next?
3. **Prediction.** Does radio improve a pit-stop model for races it has not seen?

## How it works

1. Collect about 15,200 radio clips (2018 to 2026) from the Hugging Face `MikCil/f1-team-radio` dataset and the OpenF1 API, with lap, pit, stint, race-control and weather data from OpenF1 (2023 onward).
2. Transcribe every clip with an open speech model.
3. Place each message on a lap using its timestamp and the lap timing data.
4. Find claims with a fixed word list: "box now", "box next lap", "stay out", tyre complaints and so on.
5. Check each claim against what happened next: did a real tyre stop follow within a few laps? Safety Car, VSC, red-flag and wet-weather laps are excluded, because stops there are cheap or forced, not chosen.
6. Predict stops lap by lap, with and without radio, and test once on races kept sealed until the model was frozen.

## Results

### What the transcripts can and can't do

- About 18% of clips were hard to understand for me.
- Overall word accuracy is poor (the model often adds words on noisy clips), but the words that matter come through: "box" is caught in about 9 out of 10 clips that contain it.
- The claim word list is **precise but misses a lot**. When it flags a pit call it is right 84% of the time, but it only finds about 46% of real pit calls. A bare "box" is the main miss.

### Lead time: messages arrive after the stop

The most useful finding is about timing, and it applies to the public feed, not to the teams. In the broadcast data, a "box box" clip is usually timestamped about 11 seconds after the car has entered the pit lane. The call itself was spoken earlier, while the driver was still on track; the clip simply reaches the feed late. So for anyone following the broadcast, the clearest pit calls arrive as confirmations, not warnings.

A team listening to a rival's radio hears the call when it is spoken, possibly half a lap before the stop. This project can't measure that as it only sees what was aired and when the clip was stamped.

What does show up *before* a stop is the **amount** of radio. A driver's messages are about **1.5 times more frequent** in the two laps before they pit than at other times (1.55× in 2023–2024, 1.87× in 2025).

![Top phrases and radio traffic around stops](figures/phrase_discovery_top_and_traffic.png)

### Credibility

- Pit claims were followed by a real stop **about 65% of the time** (90% range 48% to 80%), after correcting for flagged messages that weren't really pit calls.
- There was **no measurable difference between teams**. With so few usable claims per team, any real difference would have to be large to show.
- No team-specific "code words" could be detected. A code would need to be used about 20 times or more in aired radio to be found, and none was.

![Credibility by team](figures/ledger_forest.png)

### Prediction: the headline test

A lap-by-lap stop model was trained on 2023–2025 and 2026 rounds 1–12, then frozen before the remaining 2026 races were downloaded. It was scored once on 2026 rounds 13–23: 11 races, 11,912 laps, 355 stops.

| | Result |
|---|---|
| Baseline vs. always guessing the average stop rate | Brier skill **+0.065** (the baseline works) |
| Radio model vs. baseline | Brier skill **−0.013** (95% range −0.028 to −0.002) |
| Ranking of laps (AUC) | 0.780 with radio, 0.777 without |
| Decision | **No improvement. Radio made the predictions worse.** |

![Calibration and headline result](figures/hazard_test_reliability.png)

**Why it lost.** Radio slightly improved the *ordering* of laps from most to least likely, but it pushed every prediction a little too high. The cause was one feature, that is, a flag for races with no radio at all. In the training data, the only races without radio were the first four of 2026, the opening races under the new regulations. The model learned "2026 races with radio have more stops", and every test race had radio. The earlier development checks could not catch this, because they ran before any 2026 race was in the training data. This explanation was found after the test and changes no result.

![Stop probability traces for three test races](figures/hazard_test_traces.png)

## Limits

- Aired radio only: a broadcaster's sample, not the teams' full channels.
- Claims are what the fixed word list finds; it misses about half of real pit calls.
- 2023–2025 regulations were not checked line by line; the 2026 Sporting Regulations (Issue 09) were used, and earlier seasons are assumed to match on the points that matter here (Safety Car, VSC, red flags, the two-compound rule).

## Data and rights

- Radio clips: Hugging Face `MikCil/f1-team-radio` and OpenF1 `team_radio`. The dataset's own transcripts were never used.
- Timing data: [OpenF1](https://openf1.org) (free historical API).
- This repo publishes code, statistics and figures only. No audio and no transcripts are included.

## Running it

Python 3.12, CPU only, about 8 GB RAM. Free software only (pandas, scipy, statsmodels, faster-whisper, matplotlib).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-lock.txt
python -m pytest -q
```

Scripts live in `scripts/` and are run as `PYTHONPATH=src python scripts/<name>.py`. In order:

| Step | Scripts |
|---|---|
| Collect and check coverage | `run_ingest_single_race`, `run_ingest_coverage` |
| Transcribe | `run_transcribe_throughput`, `run_transcribe_accuracy`, `run_transcribe_all --model medium` |
| Place messages on laps | `run_align_lag` |
| Find and score claims | `run_claims_extract`, `score_claims`, `score_pit_any` |
| Phrases and radio traffic | `run_phrase_power`, `run_phrase_discovery` |
| Check claims against stops | `run_claim_outcomes` |
| Credibility | `run_ledger` |
| Stop prediction | `run_hazard_dev`, `freeze_hazard`, `evaluate_hazard --freeze <commit>` |

Downloaded data and transcripts are cached in `data/`, which is not tracked. The accuracy steps rely on hand-labelled samples; their frozen labels are recorded by hash in `results/`. The final evaluation refuses to run twice or from changed code.

## Layout

```
src/rcl/    the working code (ingest, transcription, lap alignment, claims, phrases, outcomes, ledger, hazard model)
scripts/    one script per step; prints checks and writes results and figures
tests/      unit and fault-injection tests
results/    every number quoted above, as JSON or CSV with its data provenance
figures/    two figures per step: one checking the method, one showing the result
```
