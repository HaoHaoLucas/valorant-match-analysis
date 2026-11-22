# Offline trajectory recovery V2

Run V2 in its own directory alongside the current exporter. It consumes one round
of registered minimap observations, an ordered native frame grid, a roster and HUD
life states. The detector and classifier can run at a different cadence from the
frame grid. V2 needs NumPy, SciPy with `optimize.milp` (1.9+), and the repository
VOD runtime. The optional config enables the existing registered artwork check.

```sh
python -m src.vod_enrichment.trajectory_v2 raw.json v2/routes.json --config input.json --viewer v2/routes.html
```

The replay has input and recovered views. Set the source's media path to the local
video when using the viewer. Each successful CLI export creates a new routes file.

## Boundary with the upstream experiment

Pass the upstream producer's `raw.json` directly. The supported native input
format is `trajectory-reconstruction-2`, one round in `plot_percent` coordinates.
For each sampled observation supply native `video_ms`, `view_valid`, and a
`detections` array. Each detection needs a unique `detection_id` and a two-element
`center_plot`. Preserve even the unbound detections. The roster contains the
round's player UIDs. The native frames carry a complete roster, life state and
optional life segment ID at each timestamp.

The legacy and new upstream producers can attach a named observation through
the native player's `position_source=observed`, `identity_status=assigned`
and same-frame `observation_ids`. Only its identity vote is used. The detection
provides the coordinates. For a producer that exposes soft evidence, a detection
can instead supply `identity_scores` mapping player UIDs to strengths in [0,1].
Scores take precedence over the named vote for that detection. Optional
`shared_uids` requires at least two identified group members. Inferred coordinates
and final routes are never inputs to identity scoring.

## Solve and output

Nearby one-to-one detections form short anonymous tracks. A collision, a cut or
a gap splits the track. Clean named observations before and after a track support
candidate owners. If several named players bracket the same isolated detection,
it can supply a shared position. A round-level binary optimization chooses at
most one owner per ordinary track, with time exclusivity for each player and
constraints on implausible short transitions. A detection can remain unclaimed.
The uncertainty decision compares competing owners and overlapping tracks; this
score margin is a heuristic, not a calibrated probability.

One writer expands the selected observations onto the native frame grid. Output
uses `observed`, `tracked`, `group_shared`, `interpolated`, and `prior_only`
with a separate identity status. A one-sided estimate holds the nearest measured
location within the same valid life/view interval, with an expanding radius.
An infeasible relocation starts a new route segment. A player with no supported
location anywhere in an interval remains unlocated. Output preserves evidence
IDs and input provenance. Life and respawns come from the supplied timeline.

Evaluate the conditional coverage on the same visible, non-dead player-frames
for both methods. Inspect the accuracy of newly assigned identities as well as
their duration. This entry point is independent of the default route exporter.
