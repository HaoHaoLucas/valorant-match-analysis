# Replaying and diagnosing a broadcast round

The V2 video exporter records a private evidence bundle when requested. Ordinary
exports retain the original solver, repair sequence and output format. Use a new
directory for each run. Do not commit captures, videos, model files or traces.

## Record and verify

```sh
python -m src.vod_enrichment.trajectory_video_recovery --video match.mp4 --config match.json --map-id MAP_ID --round 1 --models models.json --output runs/capture --capture-evidence
python -m src.vod_enrichment.trajectory_evidence_replay runs/capture runs/replay --verify-native
```

The first command freezes a single full-observer or allied round. Use the same
media and registered overview as the original export. The second command
checks the receipt and reconstructs visual binding from post-NMS measurements,
then reruns the broadcast solver from the frozen detector output. The HUD, OCR
and neural networks are skipped. Pixel checks for casualties, portraits,
movement and empty locations still read the video. Use `--video` if it moved.
The digest must match. Keep the same map artwork available.

A control replay returns a nonzero exit status if the route file changed. Its
new directory contains the replay, receipt and `comparison.json`. The optional
`--no-audit` skips tracing during replay. For archived runs lacking captures,
the final route export alone cannot reproduce all intermediate decisions.

| Path | Contents |
| --- | --- |
| `native-evidence/` | [Detector candidates before NMS and appearance measurements after NMS](TRAJECTORY_NATIVE_EVIDENCE.md) |
| `evidence/initial.json.gz` | Exact detector output before scope filtering and synthetic measurements |
| `evidence/context.json` | Registered source, model and media pins, feed, return evidence, mapping and solver options |
| `decisions.jsonl.gz` | Input checks, each solver's tracks, candidates, rejected owners, support IDs and per-stage player changes |
| `raw.json` | Ordinary final input including derived anchors and verified events |
| `routes.json`, `receipt.json` | V2 output and verification hashes |

The trace begins with [input quality checks](TRAJECTORY_CONTINUITY.md). Examine
registration, confirmed life coverage and consecutive empty batches before
attributing a gap to assignment. Each solver has its own track indices.
A deferred portal trial can be rolled back. Read the last recorded state for
each player and timestamp, including any rollback. The diagnostic margin is
a heuristic and cannot certify an identity.

## Explain an exact frame

```sh
python -m src.vod_enrichment.trajectory_explain runs/capture PLAYER_UID VIDEO_MS --xy 50 120
python -m src.vod_enrichment.trajectory_explain runs/replay PLAYER_UID VIDEO_MS --capture runs/capture
```

Supply the native media timestamp in milliseconds. The optional reviewed pixel
is relative to the minimap crop. For a detection sample, the report counts raw
centers within four pixels, counts scores exceeding the frozen confidence
threshold and lists nearby retained detections. A missing retained candidate
can arise from multiple detector filters. The trace does not prove NMS caused
the loss. For an interpolated frame, inspect its support IDs and the decisions
on each side. No reference position enters the solver.
