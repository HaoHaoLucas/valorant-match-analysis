# Paired trajectory ablations

Use a dedicated checkout, process and output directory for each experiment. Freeze the release, media, registration, models, upstream receipts, PTS grid and references. Keep reference labels out of prediction. Score independent manual labels, previously inspected labels, assisted video readings and original RIB snapshots separately. Report both missing predictions and distances on the common scored population.

## Export and score

Prepare a case JSON with `reconstruction`, `config` and optional `options` accepted by `trajectory_route_export.run`. Supply paths valid from the command's working directory. Use exactly the same case for a baseline, a repeat and each disabled component.

```shell
python -m src.vod_enrichment.trajectory_route_ablation --case case.json --output runs/base
python -m src.vod_enrichment.trajectory_route_ablation --case case.json --output runs/repeat
python -m src.vod_enrichment.trajectory_route_ablation --case case.json --output runs/no-flow --disable flow
python -m src.vod_enrichment.trajectory_ablation_metrics --before runs/base --after runs/no-flow --references positions.json --output paired.json
```

Each reference supplies `round_uid`, native `video_ms`, `player_uid`, `position` in plot-percent coordinates, and a `kind` partition. Use only visible and position-evaluable labels. Different kinds may share a native player/frame cell. Repeated labels within the same kind, off-grid positions and labels for dead players fail the comparison. The evaluator checks matching media, config, roster, frames, original view validity and life states. When verified overlay recovery changes the displayed view, `display_validity_changed` counts those frames while the original picture cut stays in the comparison grid. The evaluator requires identical reconstruction digests by default. Add `--allow-reconstruction-change` when intentionally changing upstream detections. Both digests are included in the report. For a multi-round map export pass the corresponding per-round folders to the evaluator. The output counts non-dead player frames including unknown life and separately counts frames where every eligible player has a location. Camera estimates retain their ambiguity.

## Conditional solver screen

`trajectory_ablation_screen --case frozen.json --output screen-dir` reuses the producer's appearance, residual, flow and transition evidence. Each case specifies its round UID and `{path, sha256}` for `raw`, `config`, `receipt`, `references` and optional `proposals`. When proposals are omitted, the screen records a null seed count and marks the native-seed intervention unavailable. An explicitly supplied empty proposal array records zero seeds. The solver repeat checks the ordered full player state digest. Score final exports separately for interactions or consequential decisions.

Disabling two components in a single export measures their joint effect. Compare both singles against the same baseline before interpreting the joint result. For conditional effects evaluate the same player and frame in all four arms. Keep synthetic gap masks separate from naturally invisible frames. A component that did not fire on a dataset requires a targeted positive control before a removal decision.
