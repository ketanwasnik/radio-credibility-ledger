# Deviations from pre-registration

## Full metadata ingest: pre-registration committed after the run
## Full metadata ingest: S3 matching computation corrected
## Full metadata ingest: S5 failure stands
S5 = 0.922 against a bracket of at least 0.95. Of 967 out-of-window clips, the median lies 37.5 min before the race start (interquartile range 44 to 32 min before); the latest lies 50 min after the session end.
## Folder correction
## Transcription throughput: P1 failure stands
## Lap alignment: gate failed on sample size
L3n = 28 immediate box calls with a lap, against a minimum of 50; the gate fails and M3 does not start. L1 = 0.997 and L1b = 0.991 confirm that `pit.lap_number` is the in-lap and `pit.date` the pit-lane entry. L3 = 0.821 (23 of 28; 90% Wilson 0.68 to 0.91).
## Lap alignment: L4 failure stands
Median lag 93.4 s against a bracket of −30 to 90 s.
## Lap alignment: period interval not usable
The 90% interval of the period difference runs from −2,569 to 125 s. The lag sample holds a value below −2,500 s, most likely a pit entry under red flag, and the 2025–2026 period holds few races.
## Lap alignment: correction to the gate entry above
The gate entry above predates the amendment `amendment_lag_gate.md`, which supersedes two of its statements. L1b confirms neither pit-lane entry nor exit for `pit.date`: its window ran to the out-lap start plus `lane_duration`, so it passes under both meanings. The measured timing places `pit.date` late in the pit lane, and entry is taken as `pit.date − lane_duration`. M3 starts under that amendment although the gate failed.
