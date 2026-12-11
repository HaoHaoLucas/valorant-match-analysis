# Trajectory attribution and cross-series scoring

This experiment reconstructs the pre-repair ownership of archived visual evidence. It also evaluates broadcast outputs on external series using RIB only for retrospective scoring. The historical baseline is 02baf00. All inputs and generated outputs remain local.

## Historical attribution

Use the Python environment used for the broadcast exporter. Run from the project root with the project on the Python import path.

```sh
python -m experiments.trajectory_attribution.audit ARTIFACTS WORK
python -m pytest -q experiments/trajectory_attribution
```

The private ARTIFACTS tree must contain these frozen inputs.

- `trajectory-gap-blind-20261212/samples.jsonl.gz` contains the 93,138 scored coordinates from the 399-round cohort.
- `trajectory-chain-npIWz9DX/endpoint-trace.jsonl` and `gap-attribution.csv` provide time-aligned RIB endpoint references and previous diagnostic labels from eddf008.
- `trajectory-long-gap-a-native-20261211/initial-evidence.tar` contains production post-detector observations and configuration from a175521. Each checkpoint digest is checked against its capture receipt.

Use an exclusive WORK directory. The script re-applies the final observer hold rule and groups residuals over ten plot units by round, player and supporting observation IDs. On the archived cohort this yields 84 samples, 35 groups and 21 rounds. It rebuilds weighted-sum candidate generation and solves the detector-only assignment using the two-second speed window. Only the stored return boundaries are applied. Native movement detection and subsequent broadcast repairs require additional video inputs and are outside this probe. As in the previous diagnostic run, one difficult round uses identical MILP constraints with presolve disabled. Reconstructed ownership can differ from the final archive.

Read `groups.json` for per-group results and `probes/*.json` for every sampled timestamp and support endpoint. The two group labels answer separate questions.

- `first_observable` describes the reference neighborhood at the earliest auditable stage. A different anchor ID or a center shift over 0.01 plot units prevents a matched-anchor claim. A displacement over three plot units selects the endpoint for inspection. The original nearest retained detections within 2.5 plot units and the archived isolation flag are checked. A crowd means multiple retained centers or another aligned player within five plot units. Zero retained centers cannot distinguish NMS from a detector miss. When no displaced endpoint is available, sample-level labels describe only a nearby observation within 75 ms of the evaluation sample. Those proxies lack independent identity labels.
- `ownership` examines the most displaced verifiable support endpoint per group. It separates a unique top visual UID from assignment overriding that vote, re-export differences, missing references and motion between accurate endpoints. A top vote can be weak. Even a high vote at a displaced endpoint does not establish an independent portrait error. RIB clock, rendering offsets, nearby players, visibility and broadcast repairs can all matter.

## External validation

This experiment depends on two archived research helpers. Make `experiments/trajectory_long_gap` at 5c7ce4d and `experiments/trajectory_chain` at eddf008 available as additional Python import directories. They supply `capture`, `native` and `gaps`. Use 02baf00 as the production checkout for the archived suffix adapter, including registered minimap PNGs. For newer exporters supply independently frozen predictions to the scorer.

BLIND points to the private trajectory-gap-blind-20261212 archive, including corrected registration, media, dependencies and model bundle. The four additional windows cover the remaining first-half rounds of the same series. Their starts and ends were selected using the broadcast score and timer. The 14 earlier clips have been reused for a different weak-identity experiment. Keep those clips separate from new rounds. All four series share a regional broadcast style.

```sh
python -m experiments.trajectory_attribution.fresh BLIND WORK
python -m experiments.trajectory_attribution.replay WORK/initial FRESH 262-m1-r003 262-m1-r004 262-m1-r007 262-m1-r010
python -m experiments.trajectory_attribution.replay BLIND/corrected/initial ARCHIVE EARLIER_KEYS
python -m experiments.trajectory_attribution.validation CATALOG BLIND WORK ARCHIVE SCORES --fresh-routes FRESH
```

Use absolute paths. CATALOG is the original 2026 RIB catalog JSONL. Replace EARLIER_KEYS with the round IDs in `WORK/validation-freeze.json`. The first command records media, configuration and model hashes with the cohort and alignment protocol before inference. It uses CUDA. For separate jobs use `--only NUMBER` in exclusive output directories, compare freeze files, and consolidate only complete checkpoint directories from matching runs. Keep GPU admission and resource limits separate from the scoring protocol. Record any inference warning and repeat affected captures in a new directory.

The scorer admits at least two distinct kill times with unique matching victim events in the video and RIB. A pair must be within 500 ms of the median clock offset. Only live action snapshots between the first and last inlier with adjacent gaps of at most 1.5 seconds and a valid native frame within 75 ms contribute. Missing coordinates and predicted deaths remain in the eligible denominator. Report location coverage, counts within three plot units and counts over ten plot units from both adjacent RIB segments, including windows that lacked usable alignment.

Read `validation.json` and the per-round cell files. The archived RIB references are approximately one hertz. They measure spatial agreement at synchronized times and cannot certify continuous identity or motion between samples. The external sample is selected by registration availability and broadcast timing. Treat these results as a diagnostic extension.

