# Checking interpolation across a round reset

A broadcast capture can continue into the following buy phase. A V2 bracket
with one endpoint in each round can move an obscured player toward the next
spawn. Run this check on the **original** raw capture and route, alongside
the matching review, before evaluating or exporting player positions.

~~~python
from experiments.trajectory_corridor.cross_round_guard import inspect_crossings

cells = inspect_crossings(raw, route, previous=review)
withheld = {(c["player_uid"], c["video_ms"]): c for c in cells}
~~~

The function returns a sorted list of affected player and native PTS pairs.
It leaves the inputs unchanged. Each record contains `round_uid`, `player_uid`,
`video_ms`, `reason` (always `cross_round_interpolation`), `reset_ms`, `left_ms`,
`right_ms`, both `support_ids` in chronological order and the earlier
`partial_ms` detector ticks, if any. Use the captured native times without
rounding. The result is local to a single capture.

The offline review accepts `--guard-round-crossings` and stores these
records under `invalidated_positions`. A review without that option
has no such field. Pass the complete review to calibration and
`phase_alignment.protected_times` so a later operation cannot silently
restore an invalid interpolation or shift the lookup away from it.

## Evidence requirements

- The existing reset detector confirms at least three distinct portraits
  per team at widely separated spawns. It requires at least three complete
  sightings spanning at least 120 ms. The preceding three ticks must show
  players away from both spawns.
- The inspection can trace a confirmed reset back through at most 400 ms of
  consecutive partial sightings. Each needs at least five distinct centers,
  at least two per team, close to the same two confirmed spawns. The same
  novelty check applies immediately before this earlier onset. Partial
  sightings alone cannot establish a reset.
- The old-round interval must be an uninterrupted ambiguous V2 interpolation
  using the same two owned measurements. The later measurement must be near
  the new spawn, at most two seconds after the reset. Invalidation can apply
  to a long gap because it makes no estimate of the player's motion. The
  separate legacy repair in `end_reset.guard` retains its original limits.
- Cuts, replay frames, reviewed claims or conflicts in the bracket, verified
  life changes, displacement evidence and inconsistent ownership block
  invalidation. Each independent native measurement inside the bracket is
  protected, even if V2 replaced it with interpolation. Neither endpoint nor
  a frame at or after the reset is returned.

## Scoring and export

Keep every eligible player snapshot, its original nearest decoded PTS and
its life state. For a returned cell, suppress the interpolated coordinate in
the evaluated or exported view, count it as missing and retain its reason.
Include the sample in the original denominator. Preserve the existing strict,
wide and separate tail boundaries. A later step that derives a position
from independent evidence within the current round should be scored separately.

An empty result means the check found no supported withdrawal. It cannot
certify that every bracket is valid. A capture ending before the full spawn
formation or a weak observation can leave a crossing unresolved.
