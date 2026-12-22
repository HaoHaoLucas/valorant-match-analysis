# Replaying and diagnosing a broadcast round

Full observer V2 video and map exports use `observer-continuity` by default.
The first position solve produces an in-memory V2 reference. A second solve
uses the same native detections with continuity checks. Only the final pass
writes a decision trace when capture is enabled. Team-only minimaps retain
the scoped solver. Use `--no-observer-continuity` for a single original V2
pass. Use a new directory for each run. Keep captures, videos, model files
and traces private.

## Disk activity during recovery

Ordinary V2 exports pass the timeline, registration, team mapping and raw
observations to the next stage in memory. The handoff keeps the same JSON
key conversions and source digests as the file-backed detector. Final JSON
uses a larger write buffer. The exporter still reads back the completed route
to compute its receipt and publishes the round as one directory.

Evidence capture keeps the file-backed path so the native archive includes
the original detector inputs. Legacy exports retain their existing handoff.
For sustained work on removable media, stage the verified inputs on another
volume before starting multiple readers. See [paired observer evaluation](../experiments/trajectory_corridor/README.md#paired-observer-evaluation).

## Optional compact HUD life evidence

For a full observer recording with the `name_over_hp` layout, add
`--compact-life` to the V2 exporter. It requires the original 1920 by 1080
frames, named card templates and a resolved kill feed. Supplying a HUD file,
disabling death analysis or using a partial minimap bypasses this pass.

The reader runs at the normal HUD sampling times. It records only a narrow
class of red health bars obscured by compression. A gray portrait, an existing
reading, or a missing name blocks the extra cue. The original strict red band
must still cover at least 55 percent of the bar. The cue does not enter team
binding, return detection, position assignment or smoothing.

After position recovery, a second named reading within 250 ms can confirm
an unknown life state. A reading lasts at most 200 ms and stops at the next
HUD sample or a view interruption. The pass excludes prior-only positions,
the last second before the earliest evidence of a possible death, and all
later times for that player. A confirmed life state can still have no position.
Inspect `compact_life_readings` in the raw input and `compact_life` in the
receipt. An older capture without the readings must be re-extracted from
video to evaluate this option.

## Record and verify

```sh
python -m src.vod_enrichment.trajectory_video_recovery --video match.mp4 --config match.json --map-id MAP_ID --round 1 --models models.json --output runs/capture --capture-evidence
python -m src.vod_enrichment.trajectory_evidence_replay runs/capture runs/replay --verify-native
```

The first command freezes a single full-observer or allied round. Use the same
media and registered overview as the original export. The second command
checks the receipt and reconstructs visual binding from post-NMS measurements,
then reruns the broadcast solver from the frozen detector output. The HUD, OCR
and neural networks are skipped. Pixel checks for casualties, portraits,
movement and empty locations still read the video. Use `--video` if it moved.
The digest must match. Keep the same map artwork available.

A replay without `--experiment` reproduces the policy stored in the
digest-checked evidence context. Older captures without a policy use the
original V2 solver. A control replay returns a nonzero exit status if the
route file changed. Its new directory contains the replay, receipt and
`comparison.json`. The optional
`--no-audit` skips tracing during replay. For archived runs lacking captures,
the final route export alone cannot reproduce all intermediate decisions.

| Path | Contents |
| --- | --- |
| `native-evidence/` | [Detector candidates before NMS and appearance measurements after NMS](TRAJECTORY_NATIVE_EVIDENCE.md) |
| `evidence/initial.json.gz` | Exact detector output before scope filtering and synthetic measurements |
| `evidence/context.json` | Registered source, model and media pins, feed, return evidence, mapping and solver options |
| `decisions.jsonl.gz` | Input checks, each solver's tracks, candidates, rejected owners, support IDs and per-stage player changes |
| `raw.json` | Ordinary final input including derived anchors and verified events |
| `routes.json`, `receipt.json` | V2 output and verification hashes |

The trace begins with [input quality checks](TRAJECTORY_CONTINUITY.md). Examine
registration, confirmed life coverage and consecutive empty batches before
attributing a gap to assignment. Each solver has its own track indices.
A deferred portal trial can be rolled back. Read the last recorded state for
each player and timestamp, including any rollback. The diagnostic margin is
a heuristic and cannot certify an identity.

## Explain an exact frame

```sh
python -m src.vod_enrichment.trajectory_explain runs/capture PLAYER_UID VIDEO_MS --xy 50 120
python -m src.vod_enrichment.trajectory_explain runs/replay PLAYER_UID VIDEO_MS --capture runs/capture
```

Supply the native media timestamp in milliseconds. The optional reviewed pixel
is relative to the minimap crop. For a detection sample, the report counts raw
centers within four pixels, counts scores exceeding the frozen confidence
threshold and lists nearby retained detections. A missing retained candidate
can arise from multiple detector filters. The trace does not prove NMS caused
the loss. For an interpolated frame, inspect its support IDs and the decisions
on each side. No reference position enters the solver.

## Controlled experiments

Use an explicit replay to select individual alternatives. Run each switch
separately before combining them. The control receipt stays immutable.

```sh
python -m src.vod_enrichment.trajectory_evidence_replay runs/capture runs/votes --experiment temporal
python -m src.vod_enrichment.trajectory_evidence_replay runs/capture runs/marks --experiment static-marks
python -m src.vod_enrichment.trajectory_evidence_replay runs/capture runs/post --experiment overlap --experiment regions
```

- `temporal` considers unclaimed, isolated tracklets with no positive ordinary
  candidates. It requires stable team and relative identity evidence across
  150 ms bins. A second exclusive assignment handles only candidates compatible
  with existing owners. The new scores stay below the assigned-identity margin.
  These observations may affect later pixel checks and interpolation. Inspect
  `temporal_solve_history` for every pass, including provisional solves.
- `static-marks` checks the original, receipt-verified route for repeated jumps
  to weak fixed map symbols. It modifies identity votes on the replay copy
  before solving and rejects matching portrait lookbacks. See the
  [evaluation notes](../experiments/trajectory_corridor/README.md#static-map-symbols).
- `overlap` compares local two-player ownership paths bounded by clear assigned
  portraits. A single indistinguishable merged center cannot justify a swap.
  See the [paired review](../experiments/trajectory_overlap/README.md).
- `regions` can withhold a long bracket interior and provide a separate
  [reachable region](TRAJECTORY_GAP_REGIONS.md). A null point preserves the
  life state. Applications must read the region separately.

The original V2 stages retain their dependency order. The decision layer records
each stage and compares the optional overlap and region proposals against the
same final V2 state. Conflicts, invalid views, protected life or relocation
boundaries and changed observation inventories reject the whole proposed window.
An accepted abstention breaks the route on both sides. Check
`alternative_decisions` in the receipt for final counts. Provider acceptance
is provisional until this pass. Different provenance changes the file digest
even when every coordinate is identical.

## Reproduce comparisons

Use [the frozen cohort procedure](../experiments/trajectory_attribution/README.md)
to score eligible RIB reference times. For older initial checkpoints use the
following commands from the repository root. INPUTS contains one directory per
round with `context.json` and `raw.json.gz`. The first command reruns pixel checks.
The second compares both final alternatives on frozen baseline routes using
initial observations for endpoint votes. Synthetic votes added by later video
repairs may be absent there. The last command is a first-assignment-only
experiment without map or broadcast repair. It also accepts an initial evidence
tar archive.

```sh
python -m experiments.trajectory_evidence.checkpoints INPUTS BASELINE
python -m experiments.trajectory_evidence.checkpoints INPUTS ALTERNATIVES --final-only BASELINE
python -m experiments.trajectory_evidence.temporal INPUTS votes.jsonl
```

Keep covered, accurate, severely deviating and missing positions on the same
eligible set. Count changed windows and affected rounds alongside frame totals.
Use independently named native reviews for identity and recovery times.

## Replaying a full observer minimap

Both presets require a full-roster observer view. An explicit replay preset
replaces the captured policy for that replay. For continuity captures, the
replay rebuilds the original V2 reference from the frozen input before
running any checks that depend on that reference. Use one preset per run.
Keep the capture and video immutable. The receipt lists the expanded switches.
Use the same source revision and switches to reproduce a result.

```sh
python -m src.vod_enrichment.trajectory_evidence_replay runs/capture runs/recovery --experiment observer-recovery
python -m src.vod_enrichment.trajectory_evidence_replay runs/capture runs/continuity --experiment observer-continuity
```

`observer-recovery` combines checks on the original detector evidence with
local alternatives on the solved route. `observer-continuity` adds checks
before assignment and during route repair. Start with three parts of the
receipt when a player jumps or two portraits overlap.

* `continuity.focus` lists the proposed windows, number of decoded readings and
  accepted observations. The video must match the media digest. A highlighted
  sidebar slot and a unique minimap outline must agree repeatedly on native
  frames. A competing directional wedge vetoes a reading. A broken outline
  with multiple bright lobes can be discarded only if it is unclaimed, has
  negligible identity votes, vanishes on both sides and the selected portrait
  stays visible. Inspect `background_wedges` and `supporting_times` on the hit.
* `continuity.outside_surface` identifies distant off-map anchors, nearby
  duplicates and the independent on-map observation confirming the return.
  Suppression applies to one identity. Joint assignment can still move other
  players, so check the full route and the list of suppressed detections.
* `alternative_decisions` summarizes proposals and vetoes. The audit trace
  records the supporting observations and rejected windows. In an opening crowd
  the solver can revise an existing live prior using unclaimed portrait fragments
  and a measured endpoint. When another player's portrait hides the target,
  the solver checks stable same-team templates, the visible peer and the
  proposed path. A change of global segment can reflect another player's
  death. Both tracks must remain live and the underlying video must stay valid.

These three visual providers preserve missing cells and report ambiguous
estimates. They never transfer measurement ownership to the hidden player.
A visual template may come from a different valid moment in the round.
A path cannot cross a cut, a replay, a relocation or the player's death.
The solver rejects conflicting windows together, including windows that
would withdraw another path's template. Other experiments may change coverage.

### Off-surface detections in the final observer pass

If a short burst of detections falls outside the registered walkable area,
`continuity.edges` counts local proposals and vetoes. Inspect the accepted
entries in `continuity.windows` alongside the native video. This pass can only
replace an existing, continuous interval for the affected player. It keeps
the previous life timeline, other players' measurements, and the original
detection IDs in the evidence archive.

* `off_surface_local_bracket` requires two directly recognized portraits on
  each side. A dynamic program searches nearby team detections between the
  existing endpoints. A second plausible path, weak identity evidence, or a
  match between the old location and the reference portrait vetoes the repair.
* `off_surface_team_estimate` covers a narrower case after a prior expires.
  The target must return near two strong reference portraits. The solver
  traces a visible group backwards and checks a separately observed teammate
  and a named carrier. The HUD may identify that carrier even when a moving
  yellow background pattern resembles a minimap marker. Only a detached run
  outside the surface that exceeds the movement bound can be set aside.
  Its times remain in `detached_badges`. Conflicting names invalidate the
  estimate.

Both methods keep identity ambiguous. The first reports interpolation, and
the second reports extrapolation. Neither method fills an empty cell, takes
ownership of another portrait, or replaces a reviewed position.

## Persistent symbols and occluded portraits

The final observer pass also checks the following cases. Inspect the
`status` of each entry in `continuity.windows`. A proposal count alone
does not establish that a change was applied.

* `masked_carrier_relative_estimate` uses exposed portrait pixels next to a
  named carrier. It requires repeated matches against a gallery of same-round
  portraits and independent evidence inside the covered interval.
* `verified_carrier_bracket` checks the named holder on every presentation
  frame. Other holders in the round establish the offset of the yellow marker.
  Strong unused detections determine the path. Weaker boxes and the aligned
  marker can veto the fit. The accompanying `carrier_windows` report records
  calibration IDs, weakly supported spans and rejected marker matches.
* `map_hole_team_estimate` looks for fixed symbols inside small enclosed
  gaps in the map artwork. The same symbol must also occur when the assigned
  player is dead or independently seen elsewhere. The repair needs a visible
  portion of the missing portrait behind a teammate, repeated on native
  frames. The algorithm excludes the suspect observations and their dependent
  measurements from the portrait gallery. See `map_holes` for screening counts.
* `landmark_portrait_bracket` checks repeated low-texture red marks on the
  map surface. A separate, continuous and unclaimed portrait must match the
  target. When identity votes are sparse, a nearby uninterrupted return with
  three strong observations is required. See `landmark_windows` for vetoes.

The four methods retain ambiguous identity. They record supporting IDs,
rejected detections and uncertainty, and distinguish interpolation from
endpoint holds. They do not extend the route over cuts or change life states.
The arbiter rejects overlapping proposals, attempts to retire another
proposal's evidence and adjacent replacements that together break the speed
limit.

For batch replays, see [paired observer evaluation](../experiments/trajectory_corridor/README.md#paired-observer-evaluation).

## Experimental recovery of a detached stationary track

Run the full observer continuity preset with one additional retrospective
pass on the same capture. This experiment does not change default exports.

```sh
python -m src.vod_enrichment.trajectory_evidence_replay runs/capture runs/sustained --experiment observer-sustained
```

A weak cluster of stationary detections can pull several seconds of one-sided
estimates or interpolation away from the player's path. The pass considers
the cluster and all contiguous positions that depend on it together. It
requires repeated independent portraits of the player immediately beside
the window and a continuously supported teammate path near that endpoint.
Diverging teammate paths, conflicting portraits, protected evidence, map
or speed violations and breaks in the window veto the change.

Only accepted windows in `sustained.windows` change the output. The
`detached_team_estimate` method reports extrapolated positions with ambiguous
identity. Each estimate references the supporting detections without claiming
the teammate's observations. A player can separate from the group while
hidden. Score these estimates separately on held-out series before considering
a default change.

## Experimental observer reacquisition

Run both post-continuity passes on the same full observer capture.

```sh
python -m src.vod_enrichment.trajectory_evidence_replay runs/capture runs/reacquisition --experiment observer-reacquisition
```

The second pass compares simultaneous Yoru portraits and checks stationary
locations against measured flanks and nearby teammates. A stalled portrait
requires additional evidence such as a surviving alternative, a corroborated
charge change, a straight departure with a turning rival, or a moving track
that continues across a tracker reset. A cluster of visible teammates can
support an estimate when individual portraits overlap. A short gap before
reacquisition stays missing.

Inspect `reacquisition.windows` in the receipt. Each accepted window records
the discarded detection IDs, supporting evidence and affected time range.
Both `surviving_portrait_estimate` and `reacquired_team_estimate` retain
ambiguous identity and extrapolated positions. They cannot establish that a
hidden player stayed with the group. The pass preserves life states and
existing breaks, and rejects conflicting ownership, unsupported joins and
out-of-bounds positions. Evaluate the preset against the same capture and
frozen clocks on independent series before enabling it by default.

## Experimental recovery of overlapping minimap centers

Run the full observer chain with the additional overlap pass.

```sh
python -m src.vod_enrichment.trajectory_evidence_replay runs/capture runs/overlaps --experiment observer-overlap-recovery
```

This preset extends `observer-reacquisition`. It looks for a second unclaimed
detection near a measured teammate when exactly one live teammate is missing.
At least ten pairs spanning a second must support the same foreground player.
The pass keeps the original life states and breaks, leaves teleport occlusions
empty, and records `overlapping_center_estimate` as extrapolated with ambiguous
identity. Neither detection is transferred to the missing player. Inspect
`support_ids` to see the contributing detections.

Repeated pairs can also support rejecting an isolated stationary measurement.
An opening prior dependent on that measurement may be revised only within the
first second, while it remains conditionally alive and close to the supporting
teammate. When two Yoru sightings are separated by an overlap, the visible
group must support the intervening movement and an independent portrait must
remain after the assigned portrait stalls and disappears.

The receipt and comparison contain `overlap_recovery.windows`. Count newly
available estimates separately from corrections to existing positions. Check
the affected windows against the same clocks and raw snapshots, including
cases where the second detection could be a duplicate or a decoy. Default
exports and team-scoped processing are unchanged.

### Intermittent secondary centers

```sh
python -m src.vod_enrichment.trajectory_evidence_replay runs/capture runs/chain --experiment observer-overlap-chain
```

This opt-in preset runs after `observer-overlap-recovery`. It can follow the
unclaimed second center as different teammates move in front of it. At least
ten native pairs spanning 1.2 seconds are required. Pairs must cover at least
27% of the detector ticks and no gap between retained pairs may exceed 1.8
seconds. The foreground must be directly identified in at least 35% of the
pairs. Neither the preceding estimates nor the filled frames count as pairs.

A missing frame can carry a tracker break. The pass preserves that break and
checks movement against nearby observations on both sides, including the
nearest strongly identified portrait within 2.5 seconds. When two nearby
proposals imply an implausible jump, the one with more native pairs takes
priority, then the one with more direct foreground observations. The pass
rejects conflicting portraits, invalid views, life changes and protected
relocations. Only empty positions are filled. Each `overlap_chain_estimate` retains ambiguous identity,
extrapolated position provenance and references to the contributing detections.

Inspect `overlap_chain.windows` in the receipt or replay comparison. Each entry
lists the foreground players, the number of native pairs and the number of
changed frames. Count newly covered raw snapshots separately from changed
video frames when evaluating the run.

### Hidden teammates and delayed separation

```sh
python -m src.vod_enrichment.trajectory_evidence_replay runs/capture runs/hidden --experiment observer-hidden-teammate
```

This full-observer experiment extends `observer-overlap-chain`. It rechecks
the original detection IDs at a shared group or double center. A continuously
measured teammate can then support up to 2.2 seconds of missing positions on
one side, or a gap of up to 6 seconds between observations of the same pair.
The offset between the two centers fades over 1.2 seconds on a one-sided
extension. With evidence at both ends, the offset varies linearly relative
to the measured teammate path. The filled points cannot seed another extension.

A separate check revisits isolated, stationary assignments outside the map
surface. A unique measured path must agree with both flanks, including the
approach to a player who has just separated. For a single flank the original
pair must be independently recoverable, with direct foreground identification
on at least 75% of native ticks and limited movement. These proposals use the
existing checks on rejected observations, retained references and carrier
evidence before changing any frames. A verified displacement, a different
life segment or a camera cut cannot form a bridge.

Use `hidden_teammate.windows` in the receipt or comparison to separate
`entry`, `departure` and `bracket` fills from `reunion` and `paired_flank`
corrections. Filled positions use `hidden_teammate_estimate`. Corrections use
`reacquired_team_estimate`. Both keep ambiguous identity and extrapolated
position provenance. Evaluate corrections and new coverage separately.

### Rechecking disputed observations

```sh
python -m src.vod_enrichment.trajectory_evidence_replay runs/capture runs/anchors --experiment observer-anchor-recovery
```

This full-observer preset runs after `observer-hidden-teammate`. It revisits
existing positions and their supporting detections together. The default
export and the earlier presets remain unchanged. Inspect
`anchor_recovery.windows` in the receipt or replay comparison for the reason
and evidence behind each decision.

| Reason | Evidence required for a correction |
| --- | --- |
| `repeated_site` | A weak, stationary detection recurs while the player is independently visible elsewhere. A measured teammate and a second nearby player support a single alternative cluster. |
| `surviving_turn` | Two Yoru portraits separate. Only the turning portrait persists through a tentative relocation and agrees with the landing. The last stationary detection may have supported a short hold immediately before occlusion. |
| `recurring_landmark` | The landmark pass has repeatedly rejected detections at the same site. A dense sequence of unused centers leads to the first corrected portrait. |
| `short_burst` | A brief cross-team assignment seeds a long interpolation. The opponent has direct observations on both sides of the overlap, and independent centers near a measured teammate agree with the returning player. |

The pass keeps the original relocation event, occlusion and landing intact.
A blank video frame before a landmark check stays blank. Across a tracker
restart, each estimated segment needs its own measurements. With a shared
detection, the other player's position and references stay unchanged. All
revised positions keep ambiguous identity and extrapolated provenance under
`surviving_portrait_estimate` or `reacquired_team_estimate`. Count changes at
the original reference timestamps separately from the number of video
frames revised.

### Separating portraits and recovering covered players

```sh
python -m src.vod_enrichment.trajectory_evidence_replay runs/capture runs/portraits --experiment observer-portrait-recovery
```

The full-observer preset extends `observer-anchor-recovery`. The three
additional passes run in this order. Each reads the current ownership of the
native detections. The default export keeps its previous settings.

| Receipt field | Evidence and limits |
| --- | --- |
| `yoru_tracks` | A visible charge change and a sustained alternate portrait must agree with either the original portrait remaining after a switch or a measured return toward the other portrait. The pass preserves relocation breaks and empty transit frames. |
| `candidate_paths` | Reconsider a stationary assignment when both ends select the same sequence of unused centers, or independent measurements of a teammate support the path through overlap and separation. |
| `companion_gaps` | Fill only eligible empty positions. One measured teammate must agree with contacts around or inside the gap. A second plausible track, incompatible neighbors or protected movement can veto the estimate. |

Use the individual flags `yoru-tracks`, `candidate-paths` and `companion-gaps`
with the expanded anchor preset to run ablations. Each stage has its own
windows and changed frame count in the receipt and comparison. Estimates
preserve ambiguous identity and their supporting detection IDs. Report
corrected locations separately from newly covered reference snapshots.

For `observer-portrait-recovery`, an unused portrait must also be independent
of other players' support, identity and native-neighbor references throughout
the round. This includes references on later frames. A measured foreground
teammate may still support a nearby estimate as the foreground.

Each accepted `companion_gap_estimate` starts a separate path. Once the
native view, life, movement and evidence checks pass, only internal breaks
created by the missing positions are cleared. The first frame stays split
from the preceding path, and the next original position is untouched. The
speed check covers every new internal link before publication.

### Rechecking disputed assignments

```sh
python -m src.vod_enrichment.trajectory_evidence_replay runs/capture runs/relinked --experiment observer-relink
```

This optional full-observer replay starts with `observer-portrait-recovery`.
The four checks run in order on the updated timeline. Each has a separate
entry in the receipt and comparison. The default export is unchanged.

| Receipt field | Evidence required |
| --- | --- |
| `static_recovery` | A stationary cluster has weak team and identity evidence. Independent centers lead back to a measured return, with a unique covering teammate required for an obscured start. |
| `disputed_chain` | Repeated identification flanks a chain of isolated assignments. A competing path must connect both ends through unclaimed centers with repeated identity evidence. A distant, similarly supported fork blocks the change. |
| `crowd_relink` | The same opponent occupies the disputed location on both sides of a brief switch. One measured teammate must account for the covered player's departure and return. |
| `long_bridge` | Repeated residual centers contradict an 8–20 second interpolation. Following a teammate through a longer gap requires measured contact with that same teammate at both ends. |

Revised coordinates are estimates with ambiguous identity. Independent
centers already rejected by earlier passes cannot be recycled. The checks
preserve native life and movement boundaries. Record the clock policy and
the evaluated interval separately when comparing results. Extending to
the start of the action phase can expose failures before the first kill.

### Reviewing an overlap at the start of a round

```sh
python -m src.vod_enrichment.trajectory_evidence_replay runs/capture runs/opening --experiment observer-opening
```

This optional full-observer preset runs the three checks below after
`observer-relink`. Each check sees the previous accepted changes. The
original presets and the export default keep their existing behavior.

| Receipt field | When a position may change |
| --- | --- |
| `opening_group` | A single moving teammate explains an opening hold or a long interpolation. Three independent portraits confirm each available endpoint. An opening hold also needs repeated overlaps with two other teammates. |
| `opening_reconnect` | A stationary detection recurs while the player is visibly elsewhere. A chain of same-team centers leads to a confirmed return after an unsupported prior. A competing route with similar support blocks the repair. |
| `opening_approach` | A single weak, uncolored detection anchors a long opening hold. Frames from the preceding four seconds must show the missing portrait moving into the only stationary teammate. Later independent portraits supply appearance templates only. |

The last check uses the original video with the capture's media digest.
It skips the repair when the preceding frames are unavailable, overlap a
known replay or another round, or fail the visual checks. The receipt
includes the sampled presentation times and the template detection IDs.
Estimates retain ambiguous identity. Teammates keep their observations,
and tracking breaks remain in the output.

### Checking identity conflicts during an overlap

```sh
python -m src.vod_enrichment.trajectory_evidence_replay runs/capture runs/crowds --experiment observer-crowds
```

This full-observer replay extends `observer-opening`. All previous presets
and the default export retain their existing behavior. The four stages
run in the order shown. Each stage rechecks the current route against
native observer evidence and reports its decisions in the receipt.

| Receipt field | Evidence used |
| --- | --- |
| `track_mirror` | An isolated jump coincides with an independently tracked opponent playing the same agent. The replacement must be supported on the original team. |
| `track_mixed` | Confirmed identities flank a detour with repeated stationary detections or shared centers. The return follows a tracker break after an unsupported prior. |
| `track_bracket` | A moving group explains an opening hold, or a measured departure and return expose a detour through a disputed detection. |
| `track_departure` | A compact cluster of detections with conflicting team evidence leads to a fast interpolation. A unique moving teammate and repeated independent return observations must corroborate the replacement. |

Accepted positions remain estimates with ambiguous identity. A shared
observation listed in `attribution_only_ids` loses its association with
the disputed player. The other player keeps the original evidence.
A missing or invalid minimap, a life change or a verified relocation
blocks a repair across that boundary.

### Rechecking a lost identity after an overlap

```sh
python -m src.vod_enrichment.trajectory_evidence_replay runs/capture runs/reacquire --experiment observer-reacquire
```

This optional full-observer preset runs after all `observer-crowds` stages.
The previous presets and default export are unchanged. Use the following
receipt fields to inspect the evidence for each change.

| Field | Conditions for revising a route |
| --- | --- |
| `track_overlap` | A player appears to follow an opponent using the same agent and then returns to the original group. Check both ends, shared detections, nearby teammates and any named spike evidence. |
| `track_outage` | Within one uninterrupted visible interval, the opponent takes over a stationary portrait and another portrait emerges beside a single teammate. No position is carried over a missing minimap. |
| `track_spawn` | The opening track lies well outside the registered map. A single teammate, nearby unused detections and a subsequent independent identification support a replacement. |
| `track_return` | A prior held from before the first confirmed live frame lies outside the map. Repeated unused portraits precede an independently confirmed return to the group. Only the short live hold changes. |

Positions remain estimates with ambiguous identity. In `track_overlap`,
`identity_only_ids` lists detections that another player still uses
solely for identity. The other player's state remains unchanged. In
`track_return`, a new break at the first live frame prevents a line
from the discarded prior to the estimate. The original tracker reset
and all earlier life states remain intact.

### Rechecking teleport and occlusion boundaries

```sh
python -m src.vod_enrichment.trajectory_evidence_replay runs/capture runs/boundaries --experiment observer-boundaries
```

This optional full-observer preset extends `observer-reacquire`. Earlier
presets and the default export retain their original behavior. The three
stages report accepted windows in the replay receipt.

| Field | Evidence and effect |
| --- | --- |
| `track_shift` | A named Omen HUD slot spends its ultimate, the portrait disappears between two stable positions, and a nearby teammate's portrait changes during the overlap. The estimate records separate breaks at disappearance and separation to avoid interpolating across the map. |
| `track_group` | Same-round portrait templates identify the visible part of an obscured player. A separate match on the first frame after the break can replace that frame's disputed group membership. The intervening gap stays empty. |
| `track_cover` | An opposing player using the same agent explains a disputed track. Repeated secondary centers near one teammate support a short estimate. Shared observations stay with their other owners. |

The first two stages require the registered source video. They check the
media digest and decoded presentation times before using pixels. If the
file is unavailable, those stages leave the route unchanged. The final
stage uses the captured detections. All three keep inferred positions
ambiguous. In particular, the two Omen boundaries are video estimates.
A small alignment change can place a reference sample on the opposite
side of a teleport.
