# Reviewing positions from a V2 recording

Run the reviewer from the checkout that contains the map artwork and the recovery code. Use the exact source configuration supplied to the original V2 run.

```sh
python -m experiments.trajectory_corridor.recovery_review runs/round-01 recordings.json review/round-01.json
```

Use a full observer minimap. Team-restricted captures are rejected. Portrait votes respect the original V2 per-player and observer exclusions. A possible relocation overlapping the proposed path disqualifies the corresponding support even if the landing occurs later.

### Replay a subset of the proposal rules

Use a fresh output file for every comparison. Repeat `--omit` for a combined
test. Each run recomputes the dependent proposals and resolves conflicts
against the surviving windows. Keep the same crossing guard, evidence and
other options across a pair. The production V2 switches belong to the
[observation replay](PERCEPTION.md) and are held fixed here.

```sh
python -m experiments.trajectory_corridor.recovery_review runs/round-01 recordings.json review/full.json --guard-round-crossings --carrier-video recording.mp4
python -m experiments.trajectory_corridor.recovery_review runs/round-01 recordings.json review/reduced.json --guard-round-crossings --carrier-review review/full.json --carrier-review-sha256 REVIEW_DIGEST --omit portrait_bridge --omit group_motion
```

In the second command replace `REVIEW_DIGEST` with the first command's
`sha256`. The reviewer verifies the exact capture, configuration and media
identifiers, reuses only the carrier measurements and skips video decoding.
Use either `--carrier-video` or the pinned pair of review arguments. On an
unsupported layout omit both sources and report carrier coverage as
unavailable. Omitting `carrier_path` bypasses that measurement entirely.

Use `--help` or `recovery_review.rule_names()` for all proposal names.
Omitting all names still runs the requested guard. External position tracks
and spatial calibration are separate options. Leave both off when comparing
only built-in proposals. Save the returned review digest, omitted names,
accepted windows and conflicts, including runs with no coordinate changes.

### Optional carried Spike evidence

For a native 1280 × 720 recording with the `name_over_hp` layout, pass
`--carrier-video recording.mp4` to the same command. The reviewer verifies
the recording digest and decodes every third valid detector timestamp.
The `carrier_evidence.readings` entries hold the native timestamp in
milliseconds, the player identified by the side card and the position
inferred from the minimap marker. Either reading can be null. Other
resolutions or layouts require omitting the option.

The `carrier_path` pass reserves supported positions before the marker
and group passes. It requires repeated independent
matches between a named card and a unique moving or stationary marker.
It cannot assign the marker from color alone. The fit can fill missing
positions inside its support or adjust uncertain estimates, including
a short transition back to an existing estimate. It checks adjacent
positions, map geometry, motion, camera continuity and life boundaries.
The output retains both marker and named timestamps. Inspect them when a
player drops the Spike, passes it to a teammate or uses an ability. These
estimates never grant ownership of a detection.

### Stationary artifacts and crowded positions

The remaining passes each receive the complete review so far. A conflict
with an accepted player and time withholds the new window.

- `opening_marker` checks a distant stationary portrait against registered
  artwork, the return of the player and independent visual evidence. An
  off-map machine assignment can be wrong even at high confidence. Keep
  the original detections so the proposed alternative can be inspected.
- `mid_match_marker` checks a single unsupported detection against the
  surrounding shot and independent contacts. A persistent group and
  the player's own later measurements can support a position estimate.
- `group_motion` estimates movement into or out of overlapping portraits
  and location within a stationary cluster. Its output retains ambiguous
  identity. Preserve the reported uncertainty and do not use the estimates
  as independent personal observations.
- `relocation_destination` checks for a stale position after a jump. The
  departing portrait, repeated evidence at the destination and the later
  track must agree. The estimate starts at the first supported arrival.
  Respect `break_before` on that point even if the original route held
  the old location. The interval in `discontinuity` bounds the jump.
  It does not establish the exact time of an ability cast.
- `return_detections` checks a quick excursion toward a teammate and
  back to the same place. It requires unused detections along the original
  location throughout the excursion. Both observed endpoints stay fixed.
  Only ambiguous interior points can change.

Add `--guard-round-crossings` to check for an
[interpolation into the next round](CROSS_ROUND_GUARD.md). The review
lists `invalidated_positions` with both endpoint identifiers. Treat
these positions as missing, keep the original player and time in the
denominator, and leave the life state unchanged. Calibration and phase
alignment reserve these cells. Keep the original route for comparison.

### Applying a frozen calibration

Add `--spatial-profile profile.json` to apply the [spatial calibration](SPATIAL_CALIBRATION.md)
after all review windows, including the optional Spike pass. Use a profile
fitted on separate series. The review stores its digest and a separate
`spatial_calibration.points` array. This array can be empty when the
layout is unsupported. Each entry contains `player_uid`, `video_ms` and
`position`. Apply these points to a copy after the accepted windows.
The two sets of positions are disjoint.

Use `--stabilize-motion` with a spatial profile to test local motion
fits and time-dependent registration. Compare the resulting speed,
turns and instantaneous errors on matched snapshots as well as hit rates.

Add `--visual-calibration` to that combination when the frozen profile
also contains [visual calibration weights](VISUAL_CALIBRATION.md).
This optional refinement uses isolated detections and local motion to
correct small center offsets. The output records `visual_stabilized_v1`
as the method and contains the final points to apply once.

For snapshot comparisons, build the clock on the original frames. Use
[phase alignment](PHASE_ALIGNMENT.md) for optional timing adjustments
inside the accepted interval. Report any [additional tail coverage](TAIL_CLOCK.md)
separately, keeping post-round observations apart from action time.

The input directory must contain the original `receipt.json`, `raw.json` and `routes.json`. The reviewer checks the recording, configuration, roster and native frame identities. It verifies the configuration and route digests from the receipt and records the input hashes in the new file. Keep a separate acquisition record for the raw detector file. A legacy V2 receipt does not independently authenticate that file.

Each entry in `accepted` names a player, a rule and the proposed positions at specific native video times. For offline evaluation, copy the baseline position stream and replace only slots matching both `player_uid` and `video_ms`. Treat the new positions as ambiguous estimates. Never transfer observation IDs or infer that the guiding teammate was the target. If two proposals disagree at any shared slot, withhold both complete windows and record them in `conflicts`. Previously reviewed mirror and occlusion proposals take precedence over new windows when the previous proposals agree. The original route, life states, visual detections and clock remain unchanged.

| Rule | Evidence |
|---|---|
| `mirror_path_evidence` | Check the mirrored identity and registered map traversal together. |
| `occlusion_evidence` | Estimate an obscured path from visible contacts and continuity checks. |
| `overlap_ownership` | A disputed portrait stays near a teammate between two confirmed observations. |
| `long_interpolation` | An abrupt jump leaves a player at a persistent icon. Team detections and registered terrain support an alternative. Include `web/public/minimaps` in sparse checkouts. |
| `global_assignment` | Two simultaneous copies of one portrait compete for the same player. The moving path connects the confirmed observations. |
| `weak_observation` | Missing positions have repeated weak portrait evidence or a close companion with supporting observations. |
| `opening_contacts` | At the beginning of a recording a distant stationary assignment gives way to a consistent portrait. Follow unclaimed detections backwards. A prior can follow one nearby teammate only if the stale marker persists alongside the returning portrait. |

## Reviewing early movement

The following rules run after the original seven rules. Any window touching a previously accepted player and time is withheld in full, even if the overlapping coordinates agree. Remaining alternatives use the same conflict checks. All proposals are position estimates. The rules can also fire later in the round when the same evidence appears.

| Rule | Evidence |
|---|---|
| `opening_bootstrap` | A unique teammate stays visible until a missing player separates and is identified repeatedly. |
| `occluded_return` | A stationary teammate covers a missing player within one shot. A preceding shared contact or a returning portrait supports the estimate. |
| `prior_reentry` | An unsupported location jumps away from and back to a continuous path, or an opening prior conflicts with an independently visible path. |
| `split_interpolation` | An implausible detour leads from a shared contact to an independently observed opponent playing the same agent. The original teammate stays visible through the return. |

## Resolving background detections

A registered map can identify a suspicious assignment. The artwork has approximate edges, so an isolated excursion outside the walkable area never suffices to delete or move a position. The following rules only propose alternatives with separate visual support. They run after earlier reviews, reserve previously accepted slots and withhold conflicting alternatives as complete windows.

| Rule | Evidence |
|---|---|
| `surface_portrait` | At the end of a shot, an unclaimed same-team portrait keeps moving and receives repeated identity votes while the assigned marker stays outside the map. |
| `surface_stationary` | The same stationary location is supported on both sides of a jump into the background and by detections throughout the interval. |
| `surface_companion` | Team detections link observations across a background excursion with a moving path consistent with the registered map. |

These estimates do not transfer observation ownership or update the solver. Keep the registered artwork in `web/public/minimaps` when evaluating these rules. The three rules skip Bind and recordings without adequate map support. The full reviewer rejects team-restricted captures at input validation.

### Overlapping portraits and background detections

The contact review pass reserves every earlier accepted position. Conflicting new estimates for the same player and timestamp are withheld as complete windows. All four rules operate on the observer capture and leave detection ownership, life states and solver output intact.

| Rule | Evidence |
|---|---|
| `static_marker` | A stationary off-map detection appears before and after two missing intervals, and repeatedly shows the wrong team while assigned. Identity witnesses bracket a path supported by unowned and overlapping team portraits. |
| `repeated_portrait` | Several aligned detections repeatedly vote for one identity during a physically implausible detour. An independently tracked teammate corroborates a short, traversable path between the flanking observations. |
| `crowd_pair` | A nearby teammate remains visible through a short loss of contact between two observations in the same shot. Only empty positions are filled. |
| `crowd_edge` | At a shot or life boundary, one side of a missing interval has a verified identity and nearby detections support continuing the track inside the same shot. Only empty positions are filled. |

These are offline estimates. Inspect the supporting frames before using them as evidence of a particular movement. In particular, a group centre does not uniquely locate a hidden player.

### Relocation and fast movement

The mobility pass checks the original observation stream after reserving all earlier estimates.

- `portal_return` starts a new Yoru segment when the solver has retained the departure position or drawn an implausible bridge despite repeated independent observations at the destination. The first recovered point carries `break_before: true`. Preserve this flag when displaying or exporting reviewed points. Never draw a line from the old location to the arrival. The first visible detector reading bounds the transition without identifying the exact ability activation time.
- The reverse case, `portal_future_prior`, restores the measured departure when a later arrival has been copied back to the start of a shot. It keeps a break at the shot start and marks another at the first retained arrival prior. Between the last direct reading and the observed arrival, this boundary indicates uncertainty about the jump time.
- `fast_contact` fills short gaps in a Neon track using a registered path and nearby team observations. A handoff just before a cut uses evidence only from the same side. Ambiguous, occupied or non-live frames remain untouched.

Inspect jump boundaries on the native video timeline. A shifted reference clock can move a snapshot across a discontinuity even when both video observations are correct. Keep such cases in the reported score and show timing sensitivity separately.

### Extended overlap

The extended overlap pass considers only empty positions. Earlier accepted windows retain priority.

- `sustained_overlap` requires paired portraits before and after a long absence, shared group observations on entry, and an isolated guide with three other teammates tracked independently. The estimate follows the guide with endpoint offsets and checks each visible section against the registered map and speed limit. A brief synchronized loss of the layout can span a camera change. Reject replay frames and unsupported discontinuities. Leave every invalid frame empty and preserve `break_before` on the first estimate after each interruption.
- `opening_overlap` considers an unobserved player at the start of a recording. Repeated unclaimed team detections near one teammate must lead to distinct portrait votes as the pair separates. The other live teammates must have independent detections during separation. The estimate stops at the last supported vote.

Both rules produce spatial estimates. Even when all checks pass, a nearby portrait alone cannot establish the hidden player's exact position. Inspect disappearances, camera changes and separation at native frame times.

### Stationary stacks and conflicting portraits

The final pass keeps all earlier accepted windows. If a new hypothesis would replace even one of those positions, the entire new window is withheld. Conflicting new hypotheses also abstain. These estimates leave the V2 capture, identity assignments and life states intact.

| Rule | Evidence and limits |
|---|---|
| `triple_stack` | Two teammates disappear into a stationary group and separate with distinct identities. Hold their last supported positions only while the third player stays still and the other players remain accounted for. Leave ambiguous and invalid frames empty. |
| `anchor_outlier` | An isolated remote detection or a brief cluster outside the map distorts the surrounding path. Repeated off-map detections after two expired priors require corroboration on both sides of any single invalid frame. Keep that frame empty. Require visual support near the crowd, a feasible path, and confirmed contact on both sides. |
| `drift_prior` | A weak opening detection or persistent background marker leaves a stale position far from the next observed track. Require one independently supported teammate and local evidence. |
| `false_portrait` | In an opening collision with an opponent using the same agent, require an independent native assignment and repeated free detections near one teammate. When a static decoy conflicts with a verified Yoru arrival, preserve the movement break. |
| `portrait_prior` | Follow free detections corroborated by a teammate when a distant marker persists or a later position has been copied backwards. |
| `vacated_site` | When a player leaves a previous location, require corroboration near an independently tracked teammate. Stop at the last supported observation before a loss of visibility. |
| `fifth_portrait` | When an earlier position has expired, require four other players to have separate observations, a single spare team portrait nearby and repeated identity votes. Estimate the stationary centre only between supported readings. A matching weak portrait track can confirm a single adjoining extension. Require agreement across the overlap and a traversable join before proposing only the unoccupied flank. |
| `moving_opening` | At the start of a shot, compare the moving group with separate middle and late portrait readings. Require an exact match to a previously accepted weak track and retain it unchanged. |

## Estimating motion from a single observation

The `companion_prior` rule sees the complete review above. It considers
constant positions copied forward or backward from one observation. A
second portrait reading must confirm the player on the observed side.
During the gap, only one teammate can be close enough at the point of
contact. The teammate needs frequent measurements and repeated independent
portrait readings. Another likely portrait of the player far from the
teammate disqualifies the estimate.

Two paths remain plausible while the player is obscured. The player could
stay at the last visible location or move with the teammate. The estimate
approaches the midpoint between these paths over half a second, with limits
on speed and a check against registered map artwork. It keeps the original
anchor and all previously accepted positions. The output records the guide,
anchor time and confirming observation time. These estimates do not grant
identity or observation ownership.

After a short interruption, `companion_exit` can check which teammate
remains a plausible guide. It requires a direct return, another portrait
vote and two nearby players whose observations support a stable view.
Only identity evidence can cross the interruption. The position estimates
stay on their own side of it, with the gap left intact.

The subsequent `coverage_contact` pass considers only missing rows at
the edge of a continuous shot. It checks a short retained prior against
a confirmed portrait and a uniquely supported teammate. The estimate
can extend toward the shot boundary while that teammate remains visible.
It keeps both the prior and earlier review windows fixed. A camera cut,
relocation, conflicting identity or unsafe route prevents the extension.

### Checking the path between observed positions

The `portrait_bridge` pass looks for repeated detections between two
fixed observations. It excludes centers claimed as direct or indirect
support and rejects chains sharing evidence with another player. A
candidate needs repeated identity votes, a feasible route to both
endpoints and no collision with earlier review windows. Its estimate
blends the supported path with the original interpolation. The output
includes `anchor_ms`, `witness_ms` and `evidence_ids` for inspection.

Check the original minimap alongside these estimates. Neither a stationary group nor a nearby teammate gives a unique position for a hidden player. Treat each break as a new segment.

Use a fresh output path. Freeze the review before opening replay coordinates. Score the same eligible player snapshots before and after applying it. Report losses, missing points and severe errors alongside gains. Use independent series for evaluation, and keep the separate countdown check in the paired scorer when timer evidence is available.
