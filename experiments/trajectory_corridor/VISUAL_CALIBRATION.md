# Optional visual refinement of stabilized minimap positions

This offline pass refines positions returned by [motion stabilization](SPATIAL_CALIBRATION.md). It uses a frozen model of detector center errors and a local estimate of stationary motion. It keeps the player, native PTS, identity status and set of calibrated slots unchanged.

## Fit with development recordings

Use the raw observations, solved V2 route, matching recording configuration and complete preceding review. Supply only original RIB action-phase snapshots projected with `rib_to_broadcast_plot`. Pair each one to the nearest eligible native frame using an independently fixed clock. Keep the RIB time and actual decoded PTS. Never interpolate labels or choose a time by position error.

```python
from experiments.trajectory_corridor.visual_calibration_fit import (
    fit_profile, training_pairs,
)

pairs = []
for raw, route, source, review, snapshots in development:
    # Each snapshot is (player_uid, video_ms, rib_ms, reference_xy).
    pairs.extend(training_pairs(raw, route, source, snapshots, previous=review))

profile = fit_profile(pairs, exclude_series=held_out_series_ids)
```

The pairing function retains the same isolated observations as the geometry fitter. It adds the agent from the capture roster and the confidence of the uniquely owned detector ID. Rebuild older pairs that lack these fields from the original captures. Reuse the original clock, frame choices and reviews.

Split by entire series before evaluation. Give all rounds, maps, source recordings and encodes of a series the same exclusion set. For a completely separate evaluation cohort, pass only the development pairs. Keep the frozen JSON profile, its digest, the split manifest and the input hashes in local experiment storage.

The fitter first estimates the existing per-map geometry. It then regresses the remaining two-dimensional position errors on the agent, detector confidence and the center's horizontal and vertical phases at detector input strides 8 and 16. The crop coordinates are fractions of the registered square. The detector input size comes from `detector_options`. Each training series starts with equal total weight. Five robust reweighting steps downweight errors beyond 0.25 plot units, with a ridge penalty of 100.

The visual model needs at least one agent represented by 100 direct pairs across three series and two maps. Only agents meeting all three requirements get a learned correction. The model is stored in a `visual` section bound to the geometry, detector digest, artwork and input size. The existing geometry and motion functions can still use this profile for comparisons.

## Apply the frozen profile

Use the [review command](RECOVERY_REVIEW.md) with
`--spatial-profile profile.json --stabilize-motion --visual-calibration`.
The last option requires the visual weights from the fitting procedure
above. The two calibration passes share the same reviewed recording.
Omit the visual option for the corresponding motion-only comparison.

The Python API also returns the combined mapping.

```python
from experiments.trajectory_corridor.visual_calibration import calibrate

edits = calibrate(raw, route, source, profile, previous=review)
```

Apply the returned `(player_uid, video_ms) -> [x, y]` mapping once to a copy of the reviewed trajectory. The function runs motion stabilization internally. Omit `previous` only for the original V2 stream with no prior review. No reference positions or facing labels are required for inference.

Only isolated, uniquely owned detector centers can guide a correction. Their learned offsets are averaged over 300 ms on each side using actual PTS. A wider 600 ms window can move a nearly stationary estimate toward the average of its stabilized centers. This contribution requires support on both sides and fades to zero when the local root mean squared displacement reaches 0.15 plot units. Agents without a learned offset may still benefit from this stationary estimate.

The extra pass can change only assigned direct observations and existing brackets already moved by motion stabilization. It preserves ambiguous estimates, priors, deaths, protected positions and accepted review slots. Interrupted tracks, changed detector segments, life boundaries, abrupt jumps and gaps over 120 ms split the support. The added displacement cannot exceed 0.15 plot units. Total displacement from V2 is capped at 40% of an icon diameter. Each changed step is checked against the registered artwork and the greater of 8 plot units per second and the previously stabilized step speed.

## Compare on identical observations

Compare the reviewed stream, geometry alone, motion stabilization, then visual refinement. Hold the clock, review and native frame grid fixed. Include skipped inputs when reporting coverage. Compare paired errors, threshold gains and losses, severe deviations, stationary and moving velocity errors, turns and native second differences. Report early and post-anchor windows separately, along with the same timing perturbations for every method. Retain series-level results, since individual recordings can regress even when the pooled error decreases.
