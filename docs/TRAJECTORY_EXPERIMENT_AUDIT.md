# Fixed-cell trajectory experiment audit

`python -m src.vod_enrichment.trajectory_experiment_audit` compares frozen
`display-reconstruction.json` trees with exact native PTS and stable player UIDs.
Use either `--after-root` or `--patch` with its precomputed `--patch-sha256`.
Required arguments are `--before-root`, `--reference`, and a new `--out` JSON path.
`--windows` accepts a frozen manifest containing `windows` entries with
`round_uid`, `start_video_ms`, and exclusive `end_video_ms`.

Patch JSONL records contain `round_uid`, exact `video_ms`, `player_uid`,
`position` (two plot-percent coordinates, or null), and nonempty `provenance`.
Omitted records retain the baseline. Duplicate or unmatched keys, nonfinite or
out-of-map coordinates, changed dead/invalid/ineligible cells, unknown sources,
and promotions to observed/tracked without an evidence contract are rejected.
Player and frame order and frame identifiers must remain unchanged.

All reference cells remain in the denominator, including ambiguous group
representatives and priors. Missing positions are explicit failures in coverage
and within-three fractions; a fixed-denominator mean is unavailable if any
position is missing. A scored-only mean is included separately for diagnosis.
Reports include every cell, before/after coverage, source transitions, overall,
changed-reference, selected-window and per-round metrics. Inputs are hashed
before references are read and checked again before writing the result.

These are exposed development diagnostics. Individual accuracy for invisible
players and continuous identity switches have no gold in these references.
Scoring a group representative does not establish individual identity.

## Frozen development comparison, 2026-11-18

The six-round comparison from `occlusion-anchors-002` to
`resolved-overlap-002` reproduces all 568 reference cells:

| Measure | Before | Current |
|---|---:|---:|
| Mean error, plot percent | 1.008473927215155 | 1.0823935112436909 |
| Median | 0.2601597124554413 | 0.2596455853189392 |
| P95 | 7.22614043571189 | 7.4280468894997105 |
| Within 3 | 524 / 568 | 518 / 568 |

The error-sum increase is concentrated in source changes: three interpolated
cells becoming group representatives contribute +23.5421293594; seven
shared-to-prior cells contribute +9.2209216179 net; two prior-to-shared cells
contribute +5.6581006701; one tracked-to-shared cell contributes +3.6535556984.
The three interpolated regressions have anchor status
`constraint_conflict_original_retained`: retaining an overlap representative
replaces a previously accurate interpolated point. The largest single cell is
Haven round 13 player slot 10, shared-to-prior, error 0.5757305381 to
10.2659580304. Its earlier constrained anchor has no identity proof; the current
representative falls back to a prior. These are provenance-supported selection
and fallback changes, not demonstrated classifier or continuous identity-switch
regressions.

The common visual experiment manifest has twelve four-second windows, two per
round with starts separated by at least eight seconds. Selection uses baseline
source uncertainty weights (shared=3, prior=4, interpolated=1, extrapolated=2),
without reference errors. It is still development evaluation because existing
references and summary diagnostics were exposed elsewhere in the workstream.
The manifest hash is
`10f7b55e6a200173b7ec8d48e716b91f8e7bcccca32a582541ea434d49e209ff`.

Generated manifests, full per-cell reports, and native-PTS source-crop galleries
remain local evidence under the storage policy.
