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
