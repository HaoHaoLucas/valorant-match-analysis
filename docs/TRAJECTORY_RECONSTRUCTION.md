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
graph, obstacle-aware route search, calibrated uncertainty, independent true
occlusion ground truth or full native-rate six-round visual acceptance is claimed.
