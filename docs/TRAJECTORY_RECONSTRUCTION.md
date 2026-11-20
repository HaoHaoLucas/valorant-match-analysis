# Offline reconstruction sidecars

`trajectory-reconstruction-1` keeps estimated positions separate from the existing
`trajectory-2` observations. Every published source PTS contains ten stable UIDs.
Dead players have `position: null` and may have `last_known`; unknown life with a
position is explicitly `conditional_alive`. `prior_only` can cover the entire
map. Completeness therefore does not establish accuracy.

For continuous native routes, overlap handling and synchronized map playback, see [Continuous native video routes](TRAJECTORY_ROUTES.md).

The CLI is `python -m src.vod_enrichment.trajectory_reconstruction`:

* `prepare-initialization --predictions SOURCE --output DRAFT --config CONFIG
  --review-output REVIEW.html` creates machine proposals and a local video review.
* A single initialization session per map may select different clear frames for
  different players. Click actual video evidence and confirm each player's UID.
  The page exports `trajectory-initialization-1` with reviewer and assisted exposure.
  It never automatically confirms the draft. The importer checks source SHA256,
  ten source UIDs, finite plot positions and each anchor's source-round PTS.
* `run --predictions SOURCE --config CONFIG --output NEW_DIRECTORY --sampling native
  --mode video_only --tracking CANDIDATES --initialization CONFIRMED` reconstructs
  new sidecars without modifying source predictions. Tracking and initialization
  are optional; absent visual evidence remains a broad prior.
* Add `--resume` to reuse verified completed bundles. Input and reconstruction
  code hashes must match the manifest, and completed JSON hashes must match their
  receipts. Use a new output directory after changing code or inputs.

Tracking candidates are keyed by source bundle key and retain query IDs, machine
identity proposals, model visibility, direction, native PTS and real detection
anchors. They are estimates, not new observations or confirmed identity labels.
Video-only rejects explicitly RIB-derived input. Product assisted mode is separate.
The review page shows source types and uncertainty and can overlay the inverse
registration on local video. It does not create additional evidence.

Development evidence lives under ignored
`exports/vod_enrichment/trajectory/reconstruction/20261112/`. The TAPNext++ canary
uses independent recurrent states and independent terminal machine detections.
Model loading, point visibility, anchor reconstruction and visual overlays are
diagnostics; independent position/identity accuracy remains unaccepted.

CP-SAT is optional at import time. Inspect the actual association backend/status;
greedy fallback does not demonstrate CP-SAT execution. No complete map corridor
graph, obstacle-aware route search, calibrated uncertainty or independent true
occlusion ground truth is claimed. The newer six-round development replay checks
described below do not establish independent accuracy.

## Occlusion and missing detections

The experimental `trajectory-reconstruction-3` sidecar adds sustained overlap
groups, candidate member sets, per-frame shared regions and revision records.
Existing v1/v2 readers remain supported. The selected identity classifier and
the original observation/reference files remain unchanged.

The offline pipeline has three commands:

1. `python -m src.vod_enrichment.trajectory_occlusion_native --predictions SOURCE
   --config CONFIG --checkpoint MODEL --source-root TRACKER_SOURCE
   --expected-sha256 SHA --output NATIVE` decodes complete rounds at native PTS.
   Add `--repo-root ASSET_ROOT` when a sparse checkout omits map images. Frozen
   detector observations restart independent forward/backward point tracking
   at periodic and overlap/count-drop boundaries. Invalid views and cuts split
   tracking. Unsupported tails remain in the full timeline. Completed segments
   have hash-checked receipts for resumption; use a new output after code changes.
2. `python -m src.vod_enrichment.trajectory_occlusion_batch --predictions SOURCE
   --config CONFIG --native-root NATIVE --output RECOVERY --references REFERENCES`
   processes completed native rounds. It writes paired baseline/recovery outputs,
   group audits, comparisons and review pages. References are optional and used
   only after reconstruction. Re-running processes newly completed rounds.
3. `python -m src.vod_enrichment.trajectory_occlusion_recovery --baseline BASELINE
   --predictions SOURCE --config CONFIG --key BUNDLE --classifications RAW
   --direct BINDINGS --tracking TRACKING --output NEW_DIRECTORY` applies the
   recovery layer to an existing native reconstruction for diagnostics.

Fresh raw identity evidence on separate frames supports group membership.
Entry and exit evidence corroborate definite machine members; one-sided or
competing spatial explanations remain candidates. Tracker UID hints, old global
assignments and a missing-player count cannot establish a hidden member. A
visible foreground observation is not copied as observations for hidden peers.
Separation evidence can revise earlier group membership, but symmetric hidden
routes remain ambiguous. There is no claim that a feasible graph solution proves
the unique identity of every path.

Short gaps use a constant-velocity Kalman/RTS estimate within the same life and
valid-view segment: interpolation up to 2 seconds and one-sided extrapolation up
to 0.5 seconds. Longer gaps retain an explicit point and growing uncalibrated
region as `prior_only`. Inconsistent directional supports retain separate region
hypotheses instead of averaging incompatible paths. Estimates never become new
visual anchors. Death stops current position output; revival starts fresh life
evidence. The batch runner fits motion parameters from isolated clear detections
in the other frozen rounds of the same map, excluding the target round and all
human evaluation references. These are model-derived calibration tracks, not
gold trajectories. Insufficient calibration falls back to disclosed conservative
defaults. Uncertainty remains uncalibrated in either case.

Evaluation separates actual observations, tracked points, shared regions, short
gap estimates and broad priors. Prior-only positions do not improve evidence
coverage. Individual-position error excludes shared regions; visible-reference
region containment is a different metric. Hidden group membership precision is
not evaluated without explicit gold member sets. Controlled detector dropout
does not count as a visual-mask experiment: that requires modified pixels and
rerun tracking. Native completeness and passing unit/browser checks do not
establish independent video accuracy or authorize a default policy switch.

The first complete development run covers six Split/Haven rounds: 21,817 native
frames and 218,170 stable player slots. Actual-video browser checks pass for all
six rounds, with unchanged numeric artifact receipts. On the 395 original
reference cells that remain individually scoreable before and after recovery,
three rounds have higher P95 position error and three tie. Shared-region cells
are counted separately; no reference labels are rewritten. Four controlled
detector-record dropout scenarios preserve the source pixels and provide only
one or two paired reference cells each. They are diagnostics, not a hidden-player
accuracy benchmark. The implementation therefore remains experimental and has
not passed accuracy acceptance or changed the default policy.

## Visible-center constraints (experimental)

`trajectory_occlusion_batch --anchor-refinement` optionally refines existing
`group_shared` cells. Reliable current detector centers, or independently agreed
bidirectional tracker positions, remain separate geometric anchors. For each
existing member, their neighborhoods intersect same-life/same-view reachable
regions from corroborated raw identities before and after the frame. Multiple
anchor explanations remain separate polygons; no average of their centers is
used. An empty intersection records a conflict and preserves the original
estimate. Identity, membership, source categories and all non-shared cells stay
unchanged. The viewer draws individually constrained estimates separately and
retains full member/anchor evidence in the canonical sidecar.

The registered avatar diameter and detector-center error define the local
overlap neighborhood. Temporal bounds include a conservative margin of three
fitted residual standard deviations plus the registered detector error. Fitted
residuals alone are not localization-error bounds; this margin is still a
heuristic, not calibrated probability. Group membership can be wrong, and a
shared estimate compatible with a visible reference does not establish the
true location of a completely hidden player.

To compare against immutable completed sidecars without rerunning models or
the association solver, use:

```text
python -m src.vod_enrichment.trajectory_occlusion_anchor_batch \
  --predictions PREDICTIONS --config CONFIG --asset-root ASSETS \
  --source-root COMPLETED_RECOVERY --native-root COMPLETED_TRACKING \
  --references REFERENCES --output NEW_OUTPUT
```

Repeat `--source-root` / `--native-root` for separately frozen batches. The runner
checks input and output receipts, preserves native timestamps and source labels,
and reports individual error separately from shared-region containment and
representative-point diagnostics. References are used only after reconstruction.

## Resolved positions leave overlap groups

Avatar-disc intersection is not missing-position evidence. The neighborhood
still uses avatar diameter, but visible capacity counts reliable distinct centers
after a separate 4-native-pixel duplicate gate. Two independently bound current
identities also cannot be demoted merely because their icons touch. Multiple
visible members retain their own detector positions while genuinely hidden
members can retain an overlap-region estimate.

Fresh unique current detector/identity bindings restore individual observations.
Published group membership excludes observed and identity-grounded tracked
players at each native frame, even when they remain contextual anchors for a
hidden neighbor. Empty groups disappear; partial splits retain only unresolved
members. Contextual participants remain in provenance, separate from current
membership. Rebuilding an older v3 sidecar clears stale group references and
circle-anchor choices before applying current evidence. These are machine
evidence gates, not a claim of human-verified identity or general accuracy.
