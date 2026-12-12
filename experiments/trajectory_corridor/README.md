# Reconstructing a candidate path from visible teammates

This offline experiment reads the direct detector evidence and the frozen V2 route. It does not take replay coordinates or names from the scoring reference. It is for full-observer recordings with a fixed roster. Run the following command from the checkout with the experiment.

```sh
python -m experiments.trajectory_corridor.apply runs/capture runs/candidate
```

The source directory must be an original V2 run with `--capture-evidence`. Use a new destination. It receives the candidate `routes.json`, an audit with the original and candidate hashes, and a comparison viewer when a path changed. A run with no eligible window copies the original route byte for byte. The candidate retains upstream provenance. Original solver diagnostics only describe the baseline.

## Interpretation

Two runs of tracked or observed samples bracket a gap. A short cluster of weak tracked positions can be inside the gap. Search the intervening native samples for a continuous path through visible detections of the same team. The path must reach the second endpoint. Transition costs favor smooth movement, frequent measurements, crowding, and centers that another player has not claimed. The solver rejects transitions above the V2 speed limit or longer than 350 ms.

A proposed path must cover at least 75% of samples, have a close teammate at 40% or more of internal path samples, and differ materially from the baseline over time. The gates are development choices. The solver skips invalid views, life changes, protected movements, sustained direct evidence and competing windows on the same team. It keeps all original detection ownership outside the replaced slots. Every interior position is ambiguous, with support references and no direct observation claim. A teammate may supply much of the path. This is a position hypothesis and does not resolve a named identity during overlap.

## Reproducing the evaluation

The local evaluation also uses `orjson`. Place original compressed V2 outputs in `WORK/inputs/ROUND.gz`. The parent of WORK must contain the historical native trajectory archives, endpoint study and archived verification windows referenced by `evaluate.py`. Run the first command with `--prepare` once, then omit that option when reusing the pinned cache.

```sh
python -m experiments.trajectory_corridor.evaluate WORK exports/vct_2026/catalog.jsonl WORK/results --prepare
python -m experiments.trajectory_corridor.view WORK/results exports/vct_2026/catalog.jsonl WORK/comparison.html
python -m pytest -q experiments/trajectory_corridor
```

The evaluator verifies route, checkpoint and replay hashes and scores identical player times. The older archive receives the current observer-prior expiry rule on both arms. The new postprocessor runs on the resulting route. Its input contains no RIB coordinates. Each modified round gets a compressed candidate, a viewer data file and per-point comparisons. Unscoreable regions remain unverified. Keep outputs outside Git.

## Short out-and-back assignments

After the visible teammate search, the experiment checks the remaining V2 assignments for brief excursions between stable observations. Each flank must span at least 1.5 seconds and contain four observed, assigned samples. The gap before trimming must be 0.5 to 10 seconds. A short run must reach at least 10 plot units from both endpoints. A nearby observation can shorten the interval. The chosen endpoints must be at most 14 plot units apart and reachable within the speed budget.

The experimental pass requires registered map artwork, rejects invalid views and protected movement or life transitions, and excludes the first pass's repairs. It follows a map bridge when one is available, otherwise it checks the sampled straight line against the map surface. Positions are interpolated estimates with ambiguous identity. The run-level method identifies the pipeline. Inspect each frame's method to distinguish `visual_team_corridor` from `bounded_excursion_bridge` and each audit window's `kind` for excursions. A smoother path can still cut off a real turn.

## Evaluating a larger archive

Freeze cohort membership and hashes before scoring. The lock is a JSON object with two mappings. `cohorts` maps each round key to `development`, `new_round` or `new_series`. `sha` maps the same keys to the SHA-256 of each uncompressed baseline route. Under ARCHIVE each ROUND directory contains done.json, receipt.json, routes.json.gz and feed.json. The catalog resolves the map replay files. Run from the checkout so registered minimaps can be checked.

~~~sh
python -m experiments.trajectory_corridor.expanded ARCHIVE freeze.json catalog.jsonl wide
python -m experiments.trajectory_corridor.expanded ARCHIVE freeze.json catalog.jsonl detector --mode detector --additional detector-keys.json
python -m experiments.trajectory_corridor.supplement ARCHIVE wide catalog.jsonl windows.json
python -m experiments.trajectory_corridor.pre_anchor ARCHIVE freeze.json wide catalog.jsonl early.json
~~~

The default archive pass tests only the short excursion rule. The detector subset needs a preselected JSON list under the keys field and a matching additional/ROUND directory with receipt.json and raw.json.gz. It runs both passes using retained native detector IDs from the matching archived capture. Count this subset once. Restrict the lossy retained mode to development diagnostics. The selected observations in a route omit unassigned centers, which can change the path search.

The main score is bounded by matched kill times. The two supplemental tools extrapolate that offset and require at least six other players and at least 75% of available peer snapshots within 100 ms to have baseline error at most three plot units. Each player contributes at most once. The windows report measures changes outside the anchors under three offsets. The early report includes all non-development rounds before the first aligned kill, including missed severe deviations. These diagnostics overlap. Keep them separate from the main score and report regressions together with improvements.
