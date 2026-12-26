# Optional spatial calibration for V2 review

Use this offline pass when the minimap has a stable, north-up broadcast layout. It produces an additional set of position estimates at existing native frame times. The default recovery review, observation ownership, life states, availability and clock stay unchanged.

## Why use native coordinates

Outline matching finds integer crop coordinates and a square size. At a width of 277 pixels, changing the crop origin by one pixel moves every projected icon by about 0.36 map percentage points. A size error grows with distance from the crop origin. The registered image and the reference projection can also have slightly different horizontal and vertical scales.

For either axis, let `q` be the V2 percentage, `o` the crop origin in pixels, `w` the square crop width and `H` the native video height. Recover the full-frame coordinate `u = (o + w * q / 100) / H`. The effective projection is `50 + 100 * (u - center) / span`. This cancels the integer crop transformation for an unchanged native detection. Detector jitter and clock error remain possible. The two axes have separate fitted centers and spans. The same layout can be compared at 720p and 1080p.

## Fit on development series

Use the same raw capture, route and source configuration as the [recovery review](RECOVERY_REVIEW.md). Supply only original action-phase RIB snapshots. Pair each snapshot to the nearest eligible decoded native frame using an independently established clock. Record its exact native PTS and RIB event time. Project the original position with `rib_to_broadcast_plot`. Do not interpolate reference coordinates, search nearby frames by positional error, or tune a round's clock using its test positions.

```python
from experiments.trajectory_corridor.spatial_calibration_fit import (
    fit_profile, training_pairs,
)

pairs = []
for raw, route, source, review, snapshots in development:
    # Each row contains (player_uid, video_ms, rib_ms, reference_xy).
    pairs.extend(training_pairs(raw, route, source, snapshots, previous=review))

profile = fit_profile(pairs, exclude_series=held_out_series_ids)
```

The fitter uses isolated, visually assigned centers at the supplied native times. It fits each artwork separately with equal starting weight per series, then reduces the influence of large two-dimensional residuals. It skips maps with fewer than 100 pairs and rejects insufficient coordinate variation. Use a separate profile for a different detector, incompatible artwork or a different minimap layout.

Keep all rounds, maps and encodes from the same series in the same fold. Freeze the profile before testing on different series. Store the JSON profile, its digest, the capture hashes and the split manifest in local experiment storage.

## Apply the frozen profile

Include `web/public/minimaps` in sparse checkouts. The artwork must match the registration digest. Use a complete observer capture and the original V2 recording configuration.

```python
from experiments.trajectory_corridor.spatial_calibration import calibrate

edits = calibrate(raw, route, source, profile, previous=review)
```

Apply the returned `(player_uid, video_ms) -> [x, y]` mapping only to a copy of the reviewed stream. Pass the complete review in `previous` to reserve accepted slots and keep them as fixed path boundaries. Omitting `previous` selects the original V2 stream with no reserved estimates. Keep the same review and profile when comparing different clock offsets. The calibration pass reads no reference positions and adds no frames.

The pass checks the capture, native size, outline homography, detector digest, overview digest and projection version. It skips unknown artwork and layouts outside the trained dimensions or location. It requires 1280 × 720 or 1920 × 1080 input. A template score alone cannot establish layout compatibility.

The default pass requires a unique visual assignment, a matching native detection and at least three quarters of an icon diameter of separation. An interpolated slot also needs two such observations of the same player in the same segment, no interruption, a gap of at most 200 ms and agreement with the bracket at the actual native time. The default pass leaves priors, group positions, ambiguous assignments, dead players and accepted review slots unchanged.

Human confirmations, verified displacements and verified returns to life in either the capture or the solution are fixed positions. Conflicting or explicitly rejected observations cannot support a correction. The same exclusions apply to training pairs.

Corrections fade near unsupported frames. A path check can reduce or discard an offset. On continuous live edges up to 120 ms apart, the corrected segment must clear the registered artwork and its length cannot exceed the larger of the original step and the existing 8 percentage points per second limit. This preserves short movement boundaries without assigning a new coordinate to a missing player. Pre-existing motion artifacts and unsupported intervals can remain.

## Optional motion stabilization

Add `--stabilize-motion` alongside `--spatial-profile` or pass
`stabilize=True` to `calibrate`. The review records
`spatial_calibration.method = "motion_stabilized_v1"`. The profile format
and its training criteria stay the same.

Changing a coordinate correction abruptly when two icons approach can
distort speed and turns. This mode estimates registration confidence from
the nearest uniquely owned center and the nearest isolated center of the
same player. Each contributes up to 40% of the profile correction. The
contribution decays to zero over 1,200 ms within one continuous span.
An existing ambiguous estimate may receive this coordinate adjustment.
It retains its original identity uncertainty and supplies no measurements.

For assigned positions, a local linear fit estimates the residual motion
at the actual native time. It uses detector centers on both sides, at
least two measurements within 160 ms, Gaussian weights with a 120 ms
standard deviation and a 300 ms horizon. The residual is capped at 0.30
plot units before the scale conversion. Missing slots, interruptions and
protected positions split the fit. The same artwork, step length and
review exclusions apply to the combined change.

## Evaluate

Measure speed, acceleration and turns on consecutive original snapshots
in addition to the position error. A correction that fades near a crowd
may move one endpoint more than the other. This can increase the error
of a movement estimate even when absolute position error decreases.
Keep the original trajectory available for comparisons and report
motion differences separately for the calibrated and uncalibrated paths.

Compare paired native positions before and after calibration on exactly the same snapshots. Include all skipped inputs in overall coverage. Report per-series medians, upper quantiles, changes in threshold hits, severe deviations and checks for newly introduced speed and wall violations. Separate early and post-anchor samples. Stress both streams with identical timing offsets and report any losses. A smaller median error does not establish improved identity recovery or timing accuracy.
