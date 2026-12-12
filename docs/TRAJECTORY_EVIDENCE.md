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

## Controlled experiments

Enable alternatives only on an explicit replay. Run each switch separately
before combining them. The control receipt stays immutable.

```sh
python -m src.vod_enrichment.trajectory_evidence_replay runs/capture runs/votes --experiment temporal
python -m src.vod_enrichment.trajectory_evidence_replay runs/capture runs/marks --experiment static-marks
python -m src.vod_enrichment.trajectory_evidence_replay runs/capture runs/post --experiment overlap --experiment regions
```

- `temporal` considers unclaimed, isolated tracklets with no positive ordinary
  candidates. It requires stable team and relative identity evidence across
  150 ms bins. A second exclusive assignment handles only candidates compatible
  with existing owners. The new scores stay below the assigned-identity margin.
  These observations may affect later pixel checks and interpolation. Inspect
  `temporal_solve_history` for every pass, including provisional solves.
- `static-marks` checks the original, receipt-verified route for repeated jumps
  to weak fixed map symbols. It modifies identity votes on the replay copy
  before solving and rejects matching portrait lookbacks. See the
  [evaluation notes](../experiments/trajectory_corridor/README.md#static-map-symbols).
- `overlap` compares local two-player ownership paths bounded by clear assigned
  portraits. A single indistinguishable merged center cannot justify a swap.
  See the [paired review](../experiments/trajectory_overlap/README.md).
- `regions` can withhold a long bracket interior and provide a separate
  [reachable region](TRAJECTORY_GAP_REGIONS.md). A null point preserves the
  life state. Applications must read the region separately.

The original V2 stages retain their dependency order. The decision layer records
each stage and compares the optional overlap and region proposals against the
same final V2 state. Conflicts, invalid views, protected life or relocation
boundaries and changed observation inventories reject the whole proposed window.
An accepted abstention breaks the route on both sides. Check
`alternative_decisions` in the receipt for final counts. Provider acceptance
is provisional until this pass. Different provenance changes the file digest
even when every coordinate is identical.

## Reproduce comparisons

Use [the frozen cohort procedure](../experiments/trajectory_attribution/README.md)
to score eligible RIB reference times. For older initial checkpoints use the
following commands from the repository root. INPUTS contains one directory per
round with `context.json` and `raw.json.gz`. The first command reruns pixel checks.
The second compares both final alternatives on frozen baseline routes using
initial observations for endpoint votes. Synthetic votes added by later video
repairs may be absent there. The last command is a first-assignment-only
experiment without map or broadcast repair. It also accepts an initial evidence
tar archive.

```sh
python -m experiments.trajectory_evidence.checkpoints INPUTS BASELINE
python -m experiments.trajectory_evidence.checkpoints INPUTS ALTERNATIVES --final-only BASELINE
python -m experiments.trajectory_evidence.temporal INPUTS votes.jsonl
```

Keep covered, accurate, severely deviating and missing positions on the same
eligible set. Count changed windows and affected rounds alongside frame totals.
Use independently named native reviews for identity and recovery times.
