# Auditing positions after the last matched kill

The two original scores keep their existing boundaries. The strict score covers
the first through the last matched kill. The wide score also includes eligible
earlier snapshots. This optional audit starts **strictly after** the last kill
used in the frozen fit. It reports action and post-round samples separately.
Keep all four denominators and their missing counts separate.

Timing support cannot certify a trajectory. Check both anchors of long
interpolations near the end of a round. A capture can contain the next
buy phase, including positions at spawn. The timer excludes that phase
when fitting the clock. A previously solved route can still contain an
interpolation using one of those positions. Keep these rows visible in
the post-round error counts.

## Usage

Use a previously validated capture, named feed and frozen route for one round.
The timer atlas must come from another series with the same HUD style. Include
the leading zero in a sample such as 0:00 along with the action countdown. The
reader supports the central 16:9 HUD on native 720p and 1080p YUV420p frames.

~~~python
from experiments.trajectory_corridor.countdown_capture import TimerAtlas
from experiments.trajectory_corridor.tail_clock_capture import capture_tail
from experiments.trajectory_corridor.tail_clock import audit_tail, fit_tail
from src.vod_enrichment.trajectory_clock import FrameIndex

atlas = TimerAtlas.load(atlas_path)
evidence = capture_tail(video_path, atlas, raw)
feed = raw["killfeed_evidence"]
frames = route["frames"]
proof = fit_tail(round_events, FrameIndex(frames), feed, sync, evidence)
# Save the proof and input digests before using the reference coordinates.
result = audit_tail(replay, rnd, frames, feed, sync, shift_ms, evidence=evidence)
~~~

Here `round_events` is a round record containing only `roundNum`,
`freezetimeEndT`, `durationMs`, `winType` and `events`. The fit needs only event types,
times and kill victim IDs. It can run with snapshot events and positions omitted.
Pass the same round with original snapshots and player states as `rnd` for scoring.
The `sync` dictionary and `shift_ms` are the previously frozen feed fit and
snapshot phase adjustment. A mismatched fit cannot open a window.

`result["timing"]` records the outcome, action end, countdown support and
interval endpoints. Each endpoint names its source and carries RIB and video
milliseconds. The outer PTS bounds are the limits of the continuous video
segment. A row must satisfy both the RIB interval and these video bounds.
`result["action"]` and `result["post_round"]` use the existing per-snapshot
scoring schema. Preserve `eligible`, `available`, `accurate` and `severe` even
for missing positions. Empty lists indicate no supported observations.

## Evidence and limits

* The reader checks the media digest, round identity and every decoded frame
  timestamp against the raw capture. An absent reading, a PTS gap over 50 ms,
  a cut, a replay or a non-live span breaks continuity. A readable timer can
  bridge up to 350 ms of invalid minimap frames. Those frames remain ineligible.
  New segments require new anchors.
* The fit uses the existing 300 ms feed delay and recomputes the matched
  interval from unique victims. Inlier timestamps must be native, visible and
  ordered. At least five distinct, ordered countdown transitions are required.
  Their median offset must be within 300 ms of the feed offset. Each estimate
  must lie within 125 ms of the median. The timer checks consistency and
  never changes the projection.
* The normal clock starts at 1:39. Its first downward edge marks one second
  after the action start. The red display begins at 85 seconds. A plant needs
  the loss of the digits followed by the triangular spike graphic. The white
  post-round transition from 0:06 to 0:05 marks one second after the outcome.
  A buy phase can resemble either the action countdown or the outcome.
  The fit checks the entire reading sequence against native PTS, then uses
  only readings from the action start through the verified round duration.
  Both limits use the frozen feed offset and allow the same 300 ms of HUD
  disagreement on either side. A later buy cannot veto a supported tail
  or supply missing witnesses. Conflicts inside these limits still count.
* On each side of a gap the fit requires independent timing evidence.
  Adjacent offsets must agree within the native frame matching tolerance
  (75 ms, inclusive). A larger disagreement excludes the entire bracket
  even when both edges are individually plausible. Longer intervals
  require sustained red digits or a sustained spike graphic and a later
  witness. A unique feed anchor can start a bracket. A split banner can
  supply a later edge only when the same graphic was traced across all
  detections and the victim has exactly one RIB death. The original feed,
  tracks, death decisions and clock remain untouched.
* The action end is the RIB explosion, defuse or final elimination for the
  corresponding win type. A timeout uses the action start plus 100 seconds.
  The remaining 5.5 to 7.5 seconds of round duration are a consistency check.
  A missing or contradictory outcome cannot supply support. A static spike
  alone cannot verify a hidden pause. This audit cannot rule out edits that
  leave both endpoints and the intermediate display indistinguishable.

Keep the atlas, media, raw capture, route, feed and reference digests with the
local audit. Compare against original RIB snapshots at the nearest actual
frame, using the existing 75 ms limit and the original boundary ramp.
Multiple encodes of one round share the same game outcome. Group them together
when splitting data or reporting the number of independent rounds.
