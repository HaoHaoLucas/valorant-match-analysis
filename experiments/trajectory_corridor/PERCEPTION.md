# Visual observations and evaluation

Start with a full observer V2 capture made with `--capture-evidence`. Keep the
receipt, source configuration, original broadcast, registered native timeline
and any pre-binding detector evidence together. Work on one round at a time.
Keep captured data, pixel archives, predictions and candidate weights outside
version control.

Keep the registered map overview in `web/public/minimaps/` when copying a
capture or using a sparse checkout. Replay checks the PNG against the
registration's `overview_sha256` before writing archives or solving. A
matching file may have a different name. The overview supplies the map
surface used by continuity checks. It is separate from captured video
pixels. Legacy sources without an overview digest retain their previous
behavior.

## Seal and replay

From the repository root, use new sibling paths for each output.

```sh
python -m src.vod_enrichment.trajectory_evidence_replay runs/capture runs/control --capture-observations runs/measured.zip --capture-pixels runs/pixels.zip --verify-native
```

The first pass decodes the broadcast for lossless pixel evidence. It records
`observations_sha256` and `pixels_sha256` in `runs/control/comparison.json`.
Save those pins with the run configuration. The default comparison exits
nonzero if the original route digest differs, even for a small numerical
difference in a diagnostic field. Inspect the differences before trusting the
control. Omit `--verify-native` for a legacy capture without native evidence.

Substitute the **saved pins** for the two digest arguments below. The solver
checks the original media digest and observation provenance. It still needs
the capture and access to the original file, but the pixel cache supplies
every requested crop without opening a video decoder. Detection, portrait
and HUD networks are not rerun. The archive holds all registered native
minimaps, a border for mark tests and the selected card reading for compatible
1080p broadcasts. A missing frame or mismatched crop must fail the replay.

```sh
python -m src.vod_enrichment.trajectory_evidence_replay runs/capture runs/repeat --observations runs/measured.zip --observations-sha256 OBSERVATION_DIGEST --pixels runs/pixels.zip --pixels-sha256 PIXEL_DIGEST
```

The replay follows the captured observer policy by default. Add `--bare`
for the underlying V2 solve or use repeated `--experiment` arguments to name
the exact optional switches. Supply a different output directory for each
run. The named `observer-continuity` preset must be used alone. Check the
expanded list under `experiments` in the comparison. A bare solve still
contains V2 reconstruction and life handling.

## Read measurements

```python
from pathlib import Path
import json

from src.vod_enrichment import trajectory_observations as visual
from experiments.trajectory_corridor.perception_association import Association
from experiments.trajectory_corridor.association_reconstruction import reconstruct

archive = Path("runs/measured.zip")
pin = json.loads(Path("runs/control/comparison.json").read_text())["observations_sha256"]
for row in visual.frames(archive, pin):
    if row["view_valid"] and row["sampled"]:
        print(row["video_pts_ms"], len(row["detections"]))

initial, feed, manifest = visual.solver_input(archive, pin)
association = Association(initial)
assignment = association.solve("motion")
measurements = assignment["measured"]
estimates = reconstruct(association, measurements)
```

The streaming rows cover the native timeline, including invalid and
unsampled frames. Zero detections on a sampled valid frame and an unsampled
frame have different meanings. A detection ID is unique within the archive.
Join using the archive pin, round, PTS and detection ID. Keep the original
`center_px` in local minimap pixels separate from `center_plot` in map units.
The frame holds HUD and killfeed evidence at the original PTS.

Pre-binding class probabilities and roster-conditioned candidate scores have
different meanings. Missing original probabilities, readability or visibility
remain null. The archive also preserves initial solver state separately. The
reader verifies the external digest and returns detached objects on every
read. Write estimates, assignments, temporal fills and subsequent decisions
to a different output. A changed weight, sampling schedule or inference
result requires a new archive and pin.

## Inspect a separate visibility model

Preserve the native BGR square before preparing classifier input. Record the
crop side and the side used in training. An adaptive pooling layer accepts
other input sizes without guaranteeing comparable predictions. For a fixed
scale experiment call `visibility_heads.classifier_crops(native_batch,
input_side=training_side)` before normalization. Use the same detections,
native pixel digests and weights for the unscaled control. Verify accuracy,
rejection and coverage by source resolution. Keep offset predictions out
of this comparison unless their coordinates are mapped to native pixels.

For an isolated offset target, pass the original crop's `native_size_px`
from `native_square_crop` or `perception_labels.label_frame` in the detection
row. The native square can have a half-pixel center when its width is odd.
Without its size, `visibility_tasks.supervision` masks the offset and keeps
the other tasks eligible.

Keep each experimental head in a separate file. Use one record for each
detection in the original archive order. Match both `detection_id` and
`video_pts_ms`. Supply class probabilities under `visibility` (clear, partial,
severe, no_portrait) and `readability` (readable, unreadable). Use a JSON
null for a head without a reading, including when both are unavailable.
Retain the crop hashes, model checkpoint digest and inference receipt with
the experiment so the input pixels can be checked independently.

```python
from experiments.trajectory_corridor import visibility_observations as auxiliary

# predictions is the ordered output of the frozen classifier on these crops.
extra = Path("runs/visibility.jsonl.gz")
extra_pin = auxiliary.seal(extra, archive, pin, predictions, model_sha256=checkpoint_digest)
for frame in auxiliary.frames(archive, pin, extra, extra_pin):
    for det in frame["detections"]:
        print(det["detection_id"], det["visibility"], det["visibility_probabilities"])
```

The displayed class is the unique top prediction. A tie or missing
distribution leaves it null. A high score for `no_portrait` describes
the crop and cannot prove a player's absence. The auxiliary readability
distribution is separate from the original scalar `readability`.
Neither the archive nor the solver input changes.

## Evaluate each stage

1. Split by series before collecting training windows. Keep reused series for
   regression. Record all candidate series, rejections, configuration and
   media digests, model lineage and any calibration decisions.
2. Check [time, registration and HUD](PERCEPTION_TIMING.md) before measuring
   perception. For every position label record the original RIB event, player
   and timestamp, the target clock, actual decoded PTS and error. Reject
   invalid views and ambiguous timing. Never interpolate a target or move a
   reference to a nearby detection.
3. Use [native sampling](NATIVE_SAMPLING.md) to compare the original cadence,
   every valid frame and video-triggered additions. Derive the trigger mask
   from the original cadence alone. Count missing coverage and incremental
   inference work separately.
4. `perception_labels.label_frame` separates original positions, visibility,
   visible identity and possible geometric support. Keep all eligible
   positions when the portrait is unreadable. Mask its identity loss. Use
   [center diagnostics](CENTER_TRAINING.md) to distinguish raw candidate
   recall, score filtering, suppression and distinct recovery of a group.
   Report visible-center results separately from geometry against snapshots.
5. `portrait_audit` measures ranked probabilities and calibration. Use
   `visibility_audit`, `visibility_tasks` and `visibility_heads` to evaluate
   independent readings and masked auxiliary objectives. Retain uncertain,
   contradictory and non-player labels in the coverage report.
6. Compare the original assignment with visual-only, motion and learned
   scores on identical observations. The learned arm requires a compatible
   frozen model. Use the same reconstruction policy across arms, or compare
   the short-support estimates separately. Require one exclusive owner per
   detection. Do not bridge an invalid view, life boundary or excluded duel.
7. Freeze predictions before loading scoring references. Report each
   series and the paired gain and loss counts, including measurement gaps,
   identity switches, error runs and alive time without a position.
   `perception_metrics` uses geometric ownership proxies. Keep those separate
   from independently readable identities. Use series as the resampling unit
   and flag small or previously exposed sets.

For one valid PTS, map player IDs to original same-time reference points in
map units and to the observer's team IDs. The witness audit accepts measured
rows from either the sealed stream or the original initial export.

```python
from experiments.trajectory_corridor import perception_metrics as metrics

items = {uid: metrics.evidence(uid, references, teams, row) for uid in references}
gaps = {uid: metrics.first_gap(item) for uid, item in items.items()}
capacity = metrics.distinct_support(items, "team_ids")
```

Keep the raw gap counts and the maximum number of references that can be
matched to distinct detections. A single center can be near two teammates
but support at most one exclusive assignment. Neither count establishes the
identity of a visible subject. Independent readings can also agree on an
incorrect hero. Preserve the ballots and report consistency with available
same-time roster evidence separately.

## Rule comparisons

Keep optional production recovery separate from
[offline review](RECOVERY_REVIEW.md). For a fixed visual input, compare the
entire observer preset, reduced subsets and bare V2. Then run the full
offline review and omissions against the same production route. Preserve
the cross-round guard when comparing proposal rules. Count unsupported
rules, proposals, conflicts, changed native positions and changed reference
outcomes separately. Rerun each combined subset so dependent proposals and
conflict resolution see the amended inputs. Individual effects need not add
up to the effect of deleting a group.

Validate on held-out series before making a default change. These utilities
leave deployed models and default policies unchanged.
