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
