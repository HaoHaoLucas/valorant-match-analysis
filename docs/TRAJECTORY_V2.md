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

## Input from the baseline pipeline

Use the existing round's `raw.json` for both the main exporter and V2. The supported native input
format is `trajectory-reconstruction-2`, one round in `plot_percent` coordinates.
For each sampled observation supply native `video_ms`, `view_valid`, and a
`detections` array. Each detection needs a unique `detection_id` and a two-element
`center_plot`. Preserve even the unbound detections. The roster contains the
round's player UIDs. The native frames carry a complete roster, life state and
optional life segment ID at each timestamp.

A baseline round identifies a named observation through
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

## Experimental broadcast entry point

Run one round with the same calibrated map source and pinned vision-model manifest used by the upstream experiment.

```sh
python -m src.vod_enrichment.trajectory_video_recovery --video match.mp4 --config match.json --map-id MAP_ID --round 1 --models models.json --output output/round-1 --device cuda
```

The source entry supplies the round interval (video milliseconds), registered minimap crop and homography, measured icon diameter, ordered roster and optional broadcast name templates. The decoder checks the registered artwork against the visible minimap on native presentation timestamps. When known, set `live_spans_ms` or `broadcast_replay_intervals_ms` in the source, keyed by round number. The outline alone cannot distinguish a replay shown with the same overlay.

The models manifest specifies the center detector, portrait model and team-color model. Optional `hud_options.layout` and `hud_options.dependency` enable the existing broadcast HUD ability reader. Name templates and visible health bars can establish round-local team colors. An explicit `--mapping` can supply a previously verified mapping. A missing mapping can leave mirrored agents unnamed. `--hud` optionally supplies matched native life and visibility readings for controlled comparisons. The decoder checks the media digest, roster and native frame grid and discards supplied coordinates.

The 15 Hz detector emits absolute identity evidence for each observed center. One V2 solve assigns tracks. The independent single-frame bindings supply portrait exemplars. The output directory contains `raw.json` with the pixel evidence, `routes.json` on the native video grid, `routes.html` for review and `receipt.json` with input hashes and plugin counts.

Each experimental option can be enabled independently.

- `--deaths` reads repeated killfeed names and measures death markers and portrait-to-glyph transitions. Only a measured last living portrait can add an observation to the solver. If visible dead readings span at least 120 ms and life then becomes unknown, V2 withholds the named location until living HUD evidence, a new life segment, or 400 ms of consistent assigned native portrait observations. While a player waits for this evidence, an unbound mirrored portrait can still be a candidate for another living player. The receipt counts only removed coordinates in `unknown_positions_withheld`.
- `--movements` uses verified native relocation events to split the affected player's movement segment. Named killfeed evidence and repeated living HUD readings can also establish a new Clove life. A sustained same-team portrait at two incompatible locations can also split the segment. This requires an isolated arrival, sustained identity on both sides, and a native-frame old-site disappearance and same-face arrival. Two native frames must support each side of the switch. One neighboring frame on each side of the detector interval can corroborate the change, and the first frame at the destination must fall after the last old detection and at or before the first new detection. These events carry pixel witnesses without inferring the ability used. The receipt counts them in `portrait_switches`.
- `--lookback` searches original pixels for named portraits within visible gaps longer than one second. `--overlap-arcs` searches around nearby icons in such windows and contributes anonymous centers. These observations enter a second V2 solve.
- `--bridge-dropouts` allows short bracketed gaps in minimap visibility to support interpolation on visible frames. Explicit cuts, replays, deaths and verified relocations remain boundaries.


## Ownership ablation

Both V2 commands accept `--scoring weighted_sum --speed-window 2000` for experimental per-frame scoring. The default uses the legacy objective and a 350 ms speed horizon. The speed horizon affects assignment only. Changes of life, view and verified relocation remain identity boundaries.

New detector records retain the geometry-adjusted `identity_scores` for the legacy reader and additionally expose `visual_identity_scores` (portrait mass times team-color evidence) and `quality_weight` (detector confidence, crowding and crop eligibility). These outputs are uncalibrated. For paired comparisons with pre-split archives, reconstruct the two fields from the original crop geometry and same-frame detections or regenerate the observations. When the fields are absent, the reader can only use the available identity scores and detector confidence.

The four modes `frame_mean`, `weighted_mean`, `frame_sum` and `weighted_sum` share frame-local anchor support for weak observations and a fixed per-track cost. A separate `legacy_quality` arm retains the old endpoint bonus. The solver receipt records the selected mode, exclusion horizon and constraint matrix size.
