# Production trajectory recovery

For a reproducible diagnostic run, use [capture, replay and frame attribution](TRAJECTORY_EVIDENCE.md).
Recording is optional. The `overlap` and `regions` experiments require explicit replay switches.

The broadcast exporter and the reconstruction `routes` command default to V2
with `observer-continuity` on full observer minimaps. Both run detection once,
solve an original V2 reference in memory, and apply the continuity preset
to an independent copy of the same detector input. This adds a position solve
and pixel checks. The receipt lists the enabled switches under `experiments`
and the continuity decisions under `continuity`.

Use `--no-observer-continuity` on either command for the original single-pass
V2 behavior, or pass `observer_continuity=False` to the Python exporter.
The scope is resolved for each round. Team-only rounds retain scoped V2.
Legacy exports, compact HUD confirmation and supplementary clock recovery
keep their existing controls.

A production round uses weighted-sum assignment, a 2,000 ms exclusion window,
portrait lookback, killfeed deaths, verified movements, the team-color chain
and visible team groups. Killfeed decoding uses one thread. Overlap arcs,
dropout bridging and the experimental yellow dual-model path are disabled.
Use the pinned center, portrait and team-color checkpoints in the broadcast manifest.

For a calibrated team-only broadcast, a model manifest can also specify
`allied_portrait` with `agent`, `checkpoint` and `checkpoint_sha256`. The
native detector stage loads this portrait checkpoint when the team's visible
roster includes that agent. Full-observer layouts and other lineups use the
manifest's base portrait checkpoint. Paths are relative to the manifest.
The raw output records the selected checkpoint hash in `provenance.agent_sha256`.

For a Hush roster, the compact portrait checkpoint must include a supervised
`hush` output. Historical checkpoints can detect a player center and still
assign a Hush portrait to a different agent with high confidence. The native
observation stage checks the class order and missing training targets before
assigning players. New compact training bundles can include Hush while
existing checkpoints retain their original label indices.

On full-observer broadcasts, the exporter checks one-sided position estimates against the native video. It can withdraw a held coordinate when the anchor portrait has disappeared, consecutive detector samples leave its site clear, and the intervening frames show a plain map patch extending beyond both sides of the icon against a recognizable surround. The player remains alive. The receipt counts withdrawn player-frames in `vacated_prior_points_withheld`, and `rejected_prior_id` identifies the original anchor.

In the full-observer V2 video export, `occluded_peer_prediction` can give a
hidden teammate a single estimated coordinate. The candidate has to follow a
continuously identified teammate and join every available measured endpoint
within one live interval. One-sided prediction also needs independent carrier
regions or a two-player group at the open end. Consecutive, separately resolved
portrait centers can supply the offset direction. Otherwise the exporter uses
the relative position at separation or entry. With coincident endpoints and no
directional evidence it labels the small offset `display_separation`.
The receipt counts predicted player-frames in `occluded_peer_prediction_points`.
The coordinates retain ambiguous identity and carry `offset_source`,
`predicted_peer_uid`, and `occlusion_anchors` for inspection in the route JSON.

Calibrate the minimap and HUD against live frames from the specific
broadcast. Check the killfeed on several occupied rows and inspect the
minimap through spectator switches. Some streams cover the feed with a
webcam or show only the observed team's positions. Keep those visibility
limits with the sample when evaluating identity or movement. Flow propels
Hush toward an anchor; Displacement can pull other players. A Hush roster
or a visible cast alone supplies neither a destination nor a teleport boundary.

```sh
python -m src.vod_enrichment.trajectory_video_recovery --video match.mp4 --config match.json --map-id MAP_ID --round 1 --models models.json --output output/round-1 --device cuda
python -m src.vod_enrichment.trajectory_reconstruction routes --reconstruction round/raw.json --config match.json --models models.json --output output/map --device cuda
```

Both V2 commands can also read the model manifest path from the per-map
`sources[map_id].models` entry, relative to the configuration file. Without
either override they use `release/models.json` at the root of the installed
checkout. An explicit `--models` takes precedence over the per-map entry. A
multi-round export writes a map index. The native round UID `215-m2-r003` and
the HUD adapter UID `215-m2:r3` both select round 3 of map `215-m2` with
`--round-uid`. Historical reconstructions can also store Stage 0 video-scoped
round IDs such as `video-lp-IlWP2raQ-split-r002`. Select these by their stored
ID or the corresponding round of the bundle's map (e.g. `270-m1:r2`).
A media-pinned, video-only input
can supply the native HUD timeline. Historical assisted-roster inputs must identify
the HUD life checkpoint and the original video-only life input lineage. Supplied
HUD timelines require an explicit input mode. Declared RIB life inputs are
rejected, including those recorded in upstream timeline provenance. Older
inputs without a media digest select
the configured video round and the decoder reads its HUD. Install the VOD
runtime including RapidOCR, and place the registered PNG overview in
`web/public/minimaps/`. Its SHA-256 must match `registration.overview_sha256`.

To use the previous multi-stage exporter with its original arguments, pass
`--pipeline legacy` to the reconstruction routes command, or
`pipeline="legacy"` to `trajectory_route_export.run`. From the broadcast
CLI, pass `--pipeline legacy` to use direct 5 Hz portrait detections as legacy
input. To replay an existing legacy input exactly, also supply its registered
native reconstruction via `--hud round/raw.json`.
The legacy exporter supports its original appearance, camera and prior options.

### Batch media verification

```sh
python -m src.vod_enrichment.media_digest match.mp4 --output batch-media.json
```

Pass `--media-digests batch-media.json` to each broadcast or reconstruction
worker. The parent reads each file once. Workers trust this manifest from
their own batch only when the resolved path, byte length and nanosecond mtime
match. A changed stamp triggers a fresh hash. Independent config/HUD/model
pins still apply. A producer replacing bytes while restoring both size and
mtime must start a fresh process and regenerate the manifest.

## Standalone assignment

The lower-level solver can also consume a round of frozen detector evidence.
It requires NumPy and SciPy with `optimize.milp`.

```sh
python -m src.vod_enrichment.trajectory_v2 raw.json v2/routes.json --config input.json --viewer v2/routes.html
```

## Evaluate native minimap centers

For a completed single-round broadcast export, use the same source configuration
that generated its `receipt.json` and `routes.json`. For a map export select the
round subdirectory. The evaluator verifies both hashes before opening the
reference. A standalone solver output needs its original broadcast registration
and freeze receipt to use this command.

```sh
python -m src.vod_enrichment.trajectory_reconstruction score-routes \
  --run output/round-1 --config match.json --reference reviewed-centers.json \
  --output scores/round-1.json
```

Record the media SHA-256 of the reviewed video, native frame timestamps in
milliseconds, and minimap pixel coordinates relative to the registered crop.
Use the registration for the round being reviewed. Both the ROI and optional
`ignore_boxes` use half-open `[left, top, right, bottom]` edges. For example,
a review with one anonymous center and one independently identified player has
this shape (replace the sample identifiers, digest, coordinates and PTS).

```json
{
  "map_uid": "example-m1",
  "round_uid": "example-m1-r001",
  "media_sha256": "<reviewed video SHA-256>",
  "frames": [{
    "video_ms": 1200.5,
    "roi_px": [20, 80, 100, 160],
    "whole_chip_inventory": false,
    "targets": [
      {"minimap_xy": [47, 125]},
      {"minimap_xy": [60, 132], "player_uid": "<roster UID>",
       "independent_uid_evidence": "Reviewer linked a readable portrait and team to the roster"}
    ]
  }]
}
```

Anonymous recall counts all positioned nondead route outputs in the ROI,
including unknown life and ambiguous identity. Every reviewed center remains
in the denominator. Each frame maximizes the number of distinct matches within
4 native pixels, then minimizes distance. The alive-only comparison repeats
the assignment on the same references using only confirmed-alive outputs.
This measures route coordinates including held or interpolated positions.

Set `whole_chip_inventory` to true only for an exhaustive review of the ROI.
An empty target list then represents reviewed background. Unmatched predictions
inside unreadable boxes are masked after matching. The report calculates
confirmed extras and precision on the fully inventoried frames. On partial
reviews, unmasked unmatched outputs are reported as unresolved.

Only independently identified targets contribute to identity counts. Leave UID
fields absent for anonymous centers and local slot labels. For named targets,
the report distinguishes a missing center, an unassigned identity, competing
centers within the radius, and a correct or wrong assigned UID. This frame
metric does not assess identity continuity between the reviewed timestamps.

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
On a full-observer minimap the final export keeps this hold for at most 5,000 ms
before or after its supporting detection. Beyond that age the position is null,
with method `expired_observer_prior` and the original `rejected_prior_id`. The
life state is preserved. The video receipt counts these player-frames in
`expired_observer_prior_points_withheld`.
An infeasible relocation starts a new route segment. A player with no supported
location anywhere in an interval remains unlocated. Output preserves evidence
IDs and input provenance. Life and respawns come from the supplied timeline.

Evaluate the conditional coverage on the same visible, non-dead player-frames
for both methods. Inspect the accuracy of newly assigned identities as well as
their duration. The standalone solver exports assignment results without running the broadcast plugins.

## Broadcast inputs and overrides

Run one round with the same calibrated map source and pinned vision-model manifest used by the upstream experiment.

```sh
python -m src.vod_enrichment.trajectory_video_recovery --video match.mp4 --config match.json --map-id MAP_ID --round 1 --models models.json --output output/round-1 --device cuda
```

The source entry supplies the round interval (video milliseconds), registered minimap crop and homography, measured icon diameter, ordered roster and optional broadcast name templates. The decoder checks the registered artwork against the visible minimap on native presentation timestamps. When known, set `live_spans_ms` or `broadcast_replay_intervals_ms` in the source, keyed by round number. The outline alone cannot distinguish a replay shown with the same overlay.

The models manifest specifies the center detector, portrait model and team-color model. Optional `hud_options.layout` and `hud_options.dependency` enable the existing broadcast HUD ability reader. Name templates and visible health bars can establish round-local team colors. An explicit `--mapping` can supply a previously verified mapping. A missing mapping can leave mirrored agents unnamed. `--hud` optionally supplies matched native life and visibility readings for controlled comparisons. The decoder checks the media digest, roster and native frame grid and discards supplied coordinates.

The 15 Hz detector emits absolute identity evidence for each observed center. One V2 solve assigns tracks. The independent single-frame bindings supply portrait exemplars. The output directory contains `raw.json` with the pixel evidence, `routes.json` on the native video grid, `routes.html` for review and `receipt.json` with input hashes and plugin counts.

Use `--no-lookback`, `--no-deaths`, `--no-movements`, `--no-team-groups` or `--no-team-color-chain` for ablations. Override the decoder budget with `--killfeed-decode-threads N`.

- `--deaths` reads repeated killfeed names and measures death markers and portrait-to-glyph transitions. Only a measured last living portrait can add an observation to the solver. If visible dead readings span at least 120 ms and life then becomes unknown, V2 withholds the named location until living HUD evidence, a new life segment, or 400 ms of consistent assigned native portrait observations. While a player waits for this evidence, an unbound mirrored portrait can still be a candidate for another living player. The receipt counts only removed coordinates in `unknown_positions_withheld`.
- `--movements` uses verified native relocation events to split the affected player's movement segment. Named killfeed evidence and repeated living HUD readings can also establish a new Clove life. A sustained same-team portrait at two incompatible locations can also split the segment. This requires an isolated arrival, sustained identity on both sides, and a native-frame old-site disappearance and same-face arrival. Two native frames must support each side of the switch. One neighboring frame on each side of the detector interval can corroborate the change, and the first frame at the destination must fall after the last old detection and at or before the first new detection. These events carry pixel witnesses without inferring the ability used. The receipt counts them in `portrait_switches`.
- `--lookback` searches original pixels for named portraits within visible gaps longer than one second. `--overlap-arcs` searches around nearby icons in such windows and contributes anonymous centers. These observations enter a second V2 solve.
- `--bridge-dropouts` allows short bracketed gaps in minimap visibility to support interpolation on visible frames. Explicit cuts, replays, deaths and verified relocations remain boundaries.

The default video pass also checks inferred paths for Omen, Chamber, Yoru,
Waylay and Phoenix, and for any player at the paired mouths of a registered
Bind teleporter. It compares the original minimap portraits at both ends and
looks for a matching portrait in transit. A verified switch sets
`break_before` at the first visible landing. The route can follow the visible
origin and destination independently and leave intervening frames unlocated.
Competing portraits, visible movement through the gap and cuts limit which
paths can be corrected. A visual switch alone carries no ability name.

When a brief occlusion separates the last origin and first destination
witnesses, the evidence may support withholding a path while the exact switch
time remains unknown. These intervals are recorded separately in
`raw.json` under `possible_visual_relocations`. The receipt counts them
separately from verified relocations. The viewer breaks the trail on arrival.

### Prior reacquisition and Bind

The final broadcast pass checks runs of held positions between measurements in
one valid life and view. A short, speed-feasible line that steadily approaches
the walkable interior from within 1.5 plot units of its edge can bridge a
localization offset. Unsupported reacquisitions retain their measured position
and carry a boundary reason. These ordinary boundaries still count in speed
audits. On the registered Bind overview a repeated assignment on both sides of
a one-way portal can trigger a native check. The exit icon is followed backwards
to its first appearance. Both mouths must change on the same frame, and the
exit texture must persist. Verified events and pixel witnesses are retained in
`raw.json`; the route carries the event ID at the first destination frame.

## Ownership ablation

Both CLIs default to `--scoring weighted_sum --speed-window 2000`. The original assignment objective is available with `--scoring legacy --speed-window 350`. The speed horizon affects assignment only. Changes of life, view and verified relocation remain identity boundaries.

New detector records retain the geometry-adjusted `identity_scores` for the legacy reader and additionally expose `visual_identity_scores` (portrait mass times team-color evidence) and `quality_weight` (detector confidence, crowding and crop eligibility). These outputs are uncalibrated. For paired comparisons with pre-split archives, reconstruct the two fields from the original crop geometry and same-frame detections or regenerate the observations. When the fields are absent, the reader can only use the available identity scores and detector confidence.

The four modes `frame_mean`, `weighted_mean`, `frame_sum` and `weighted_sum` share frame-local anchor support for weak observations and a fixed per-track cost. A separate `legacy_quality` arm retains the old endpoint bonus. The solver receipt records the selected mode, exclusion horizon and constraint matrix size.

### Broadcast artwork and clock registration

Summit trajectory references use the full display artwork's world-to-texture
transform, with horizontal coordinate `100 * (0.000075*y + 0.047401)` and
vertical coordinate `100 * (-0.000075*x + 0.978891)`. RIB viewer percentages
have a separate axis remap and inset. Regenerate Summit video priors before
using them with this projection. The map coefficients come from
[Summit map metadata](https://valorant-api.com/v1/maps/756da597-416b-c0f2-f47b-afbdf28670bc).

Bind uses the broadcast artwork coordinates `100 * (0.000059*y + 0.576941)` and
`100 * (-0.000059*x + 0.967566)`. Rebuild Bind video priors generated with
an older projection before using them. [Bind map metadata](https://valorant-api.com/v1/maps/2c9d57ec-4431-9c5e-2939-8f9ef6dd5cba).

For a north-up broadcast, the outline calibration searches at the native
resolution. For a shifted or rotated **fixed** minimap, capture a native
frame and register it with paired structural landmarks.

```sh
python -m src.vod_enrichment.calibration --frame frame.png --overview web/public/minimaps/summit.png --landmarks controls.json --output registration.json
```

In `controls.json`, give `rect` as native full-frame `[x,y,width,height]`.
The `fit` and `check` arrays each contain at least three non-collinear points.
Use different corners spanning the artwork in each set. Each point has a
unique `instance_id`, crop-local native `center_px: [x,y]` and artwork
`map_point: [x,y]` in 0–100 percent. The CLI fits a similarity on `fit`,
measures held-out native pixel errors on `check`, and rejects a held-out P95
above one pixel. Without landmarks the CLI emits an outline candidate.
The receipt distinguishes a measured error from an unmeasured candidate.

Supply the resulting object as the source's `registration`. A source can
override `registration`, `avatar_diameter_px`, `crop_margin`,
`name_templates`, `hud_layout`, `killfeed_layout`, and `replay_wordmarks` by round using
`round_layouts["13"]`. An explicit source HUD layout path is relative to
the source config; name templates use the HUD reader's 1920×1080 canvas.
The native frame size stored in a registration must match the video.

For a team-perspective minimap, set V2 `minimap_team_uid` to the visible
team's roster UID on the source or in a round layout override. This limits
published positions, death locations, and relocation evidence to that team.
HUD and killfeed life evidence still applies to both rosters. The scope
does not determine which HUD color identifies the team. Choose intervals
with one consistent perspective. A round override of `null` enables the
unrestricted minimap for that round.

On a team-perspective minimap, two distant native portraits can both score
highly for the same teammate. V2 marks the disputed player's visible frames
with `identity_conflict: true`, leaves the position empty, and preserves the
HUD life state. A confirmed named selection can restore the position at once.
Otherwise recovery requires two successive, spatially consistent portrait
observations with a clear lead over distant rivals. The resumed trajectory
starts a new segment. Replay and missing observations cannot fill that gap.

Before the first or after the last measured position in an allied player's
segment, V2 can follow consecutive native detections anchored by two adjacent,
independently assigned portrait observations. Each link needs a unique center
match in both directions. A fork, missing detection, conflicting owner or life
boundary stops the extension. The output records each center and both anchor
IDs as a tracked position with ambiguous identity. A one-sided last or next
location expires after 350 ms. The inferred identity cannot anchor another
extension.

For broadcasts with a white directional selection wedge, configure
`observer_hud.name_rect` around the single-line spectated player name, in
1920×1080 reference pixels. V2 reads the name on adjacent valid native frames.
A unique roster match and one measured white wedge at a detected portrait
bind that player on the current observation, including mirrored agents. The
white rim can receive the opposite team from a color classifier. The named
selection takes precedence there and excludes another center claiming the same
player on that observation. A missing name reader, an unreadable name, or an
ambiguous wedge leaves the usual portrait and team evidence in effect. A
readable name by itself cannot establish the player's minimap center.

For a two-color top scoreboard, `observer_hud.team_bars` accepts `red` and
`teal` portrait strip rectangles and a `portrait_height` in reference pixels.
Measure all three on the source. The model manifest supplies
`team_bar_templates` keyed by agent, each with a `path` and `sha256` for a
cropped portrait. Paths resolve relative to that manifest. The reader verifies
the bar tint and needs strong, non-mirrored roster portraits on both sides
across two native samples at least 450 ms apart in the same valid interval.
It records their timestamps and roster identities in the color mapping.
Either cue may be configured independently. A round layout may replace
`observer_hud` or set it to `null` when the presentation changes.

For a relocated or resized killfeed with the same banner styling and row
geometry, set `killfeed_layout: {"rect": [x, y, width, height]}` in
1920×1080 reference pixels. The stock strip is `[1470, 90, 450, 240]`.
The strip includes all six row positions and is scaled to the reader's
canonical dimensions. Use `killfeed_layout: null` when the broadcast
has an unsupported banner design. The scan reports `layout_disabled`,
and the default round and map exports continue with HUD life evidence only
for deaths in that round. An explicit `--deaths` requires a successfully
scanned feed. Other OCR failures still stop the default export.

The V2 live gate checks broadcast REPLAY wordmarks before reading life and
killfeed evidence. A short scan around the round can connect an opening
broadcast graphic to a nearby gameplay wordmark, covering gameplay frames
before the corner label fades in. It bridges short gaps bounded by replay
cues. After a closing graphic, it checks native frames for the returning
registered live view. Unsupported intervals remain ambiguous. Killfeed
confirmation cannot carry a banner across a replay interval.
The built-in lower-right checks recognize both orange and teal replay panels.
Additional title styles can use tight source
`replay_wordmarks` crops such as
`[{"rect_fraction":[0.82,0.89,0.97,0.96],"text":"REPLAY"}]`.
A source can also supply `clock_segments["13"]` in the existing alignment
segment format. Use broadcast-derived time spans for video-only evaluation.
With explicit segments, only half-open live intervals are eligible; pauses,
replays, missing footage and uncovered gaps have no live positions.
Untitled footage with the same overlay still needs an independent clock or
declared replay interval. Clock refinement preserves video exclusions and
retains the alignment uncertainty in snapshot comparisons.
