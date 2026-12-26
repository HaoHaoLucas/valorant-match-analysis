# Optional snapshot phase alignment

`phase_alignment.align_phase` refines the choice of a decoded frame for an existing raw replay snapshot. It needs an accepted `SnapshotClock` and an unchanged frame index. The pass is offline and opt-in. Keep the original clock for events and retain the source frames for review.

The existing clock reduces its correction close to life transitions, cuts and route breaks. A player in continuous motion can therefore be sampled too early or too late even when the estimated phase is sound. The optional pass moves halfway from that clock toward the full phase target, within a trusted stretch of the original video.

## Use

```python
from experiments.trajectory_corridor.phase_alignment import align_phase, protected_times
from src.vod_enrichment.trajectory_clock import FrameIndex
from src.vod_enrichment.trajectory_precision_clock import SnapshotClock, snapshot_boundaries

index = FrameIndex(route["frames"])
baseline = SnapshotClock(accepted_round_clock, accepted_shift_ms, snapshot_boundaries(index))
phase = align_phase(
    index,
    baseline,
    events=rnd["events"],
    round_number=rnd["roundNum"],
    action_ms=rnd.get("freezetimeEndT"),
    countdown=timer_fit,
    protected_pts=protected_times(raw, route, previous=review),
)
frame = index.nearest(phase.video_ms(t)) if phase.contains(t) else None
```

Use the original native frame index including cuts. The helper reserves reviewed points, verified movements and life returns, human confirmations and disputed assignments on either timeline. Pass these times as `protected_pts` together with any additional reserved timestamps. Its default is empty. The replay event fields used here are `type`, `t`, `actorId` and `targetId`. No coordinates are needed from either stream. The caller must verify that the timer, replay round, accepted clock and index belong to the same capture.

## Evidence

- Pass the existing `CountdownFit` from `fit_countdown` on the same round's white timer. Require at least eight distinct decreasing edges with the first transition near the opening, native frame timestamps within 1 ms, a median absolute deviation of at most 20 ms and a maximum error of at most 75 ms. The origin must agree with the accepted round start within 500 ms.
- Require at least five distinct actors at the first snapshot and four independent disappearance intervals derived from unique victim deaths. Intersect those intervals. For the opening round use the existing supported opening phase. A positive later reset also needs a short first interval, support for its timestamp and evidence excluding zero.
- A trusted estimate uses the timer origin minus the action start, effective feed offset and snapshot phase. A missing or weak timer or inconclusive reset retains the accepted shift as its target. This fallback can still change the selected frame close to a boundary. Continue using the original clock when unchanged behavior is required.
- `reason` reports `countdown` or `accepted_shift`. `target_shift_ms` is the full target. The paired tuples `ticks` and `native_ms` record every changed query and its selected video PTS.

## Optional motion checks

To follow more of the target shift when all tracks remain continuous, compute
support from the unedited recording. Pass it as `motion=support` to
`align_phase` in the example above. Reuse that support only with the same
unchanged index and review.

```python
from experiments.trajectory_corridor.phase_alignment import motion_support

support = motion_support(index, raw, route, previous=review)
```

This option uses video positions to check adjacent frames. The replay
inputs are still limited to event types, timestamps and IDs. It inherits
the reservations from `protected_times` and respects additional
`protected_pts`. The raw recording, observation stream and route can all
block a change. This includes cuts, life boundaries, disputed observations
and the intervals of possible relocations.

The original half-step remains available for assigned positions. To move
closer to the target, each adjacent step must preserve position availability
and stay within eight map percentage points per second for every player.
There must be an assigned track across that step. An uncertain position
can remain fixed with the same source and method. If it moves, both samples
must share an eligible detection claimed solely by that player on the same
segment, within 250 ms of both samples. This check grants no new identity
or ownership. Compare both modes on the same snapshots and sources.

## Limits

All players at the same replay snapshot share one PTS. The candidate starts at the original nearest valid frame. It walks at most 75 ms along actual frames and cannot cross a break or protected frame. Without motion support, each present player needs an assigned observed, interpolated or tracked position source. The pass never changes a frame, identity, life state, missing interval or recovered coordinate. It never creates a new label.

If two distinct replay ticks have original frames within 150 ms, both are frozen to prevent overlapping choices. The overrides apply only at replay snapshot timestamps. Other queries use the original clock. This sparse mapping supports snapshot lookup and should not drive continuous playback or event alignment.

For a paired comparison, keep the original snapshot IDs, missing slots and source geometry fixed. Compare position errors, threshold crossings and severe deviations. Check speed, acceleration and turns on consecutive raw snapshots. For timing sensitivity, set the same `RoundClock.shift_ms` on both arms before applying the pass. It shifts lookup times while leaving the phase estimate frozen. Include the accepted-shift fallback as a separate condition when timer coverage differs between sources.
