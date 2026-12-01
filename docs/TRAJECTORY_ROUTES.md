# Legacy continuous native video routes

For the production V2 pipeline and model manifest see [Trajectory V2](TRAJECTORY_V2.md). Commands on this page select the legacy exporter.

Run the offline route stage after producing a registered, native reconstruction with ten roster UIDs. It uses the native video and the existing reconstruction as inputs. It initializes portraits automatically from separated named observations. The route stage reads no reference labels or RIB positions. A reconstruction made with an assisted roster retains its original input mode.

```sh
python -m src.vod_enrichment.trajectory_reconstruction routes --pipeline legacy \
  --reconstruction round/display-reconstruction.json --config video-config.json \
  --observations round/video-evidence.json --output output/round-routes
```

For a multi-round reconstruction the same command without separate per-round evidence exports a map index and one directory per round. Use `--round-uid` when supplying individual-round evidence or processing one selected round.

New exports use `--native-positions` by default when the minimap geometry is available. To reproduce a baseline, pass `--no-native-positions`. The native pass recovers additional detector observations and measures motion on intervening native frames. It compares each candidate with two time-separated examples of a named portrait and checks competition from other players and centers. When supplied, `--camera-models` also helps initialize rarely identified players from repeated agent and team-color evidence. The new association step uses native appearance and timing without a readability cutoff.

An accepted detector center has source `observed` and links to its detection ID. An intervening frame located by agreement between its two endpoint portraits has source `tracked`. The connecting estimates retain source `interpolated`. Cuts, life boundaries, conflicting centers and existing shared regions constrain these updates. The export writes the proposed evidence and applied counts to `native-observations.json` and records its digest in the receipt.

The config contains the existing per-map `sources` entry with the media path, registered minimap rectangle, homography, overview digest and measured native avatar diameter. Supply the Stage 1 video evidence file when available for raw detector centers and named HUD meter readings. Without it the stage can still use the bundle's detections and native portraits. A missing registration or native video prevents recovery.

* `--portrait-round` can supply another disjoint round of the same asset, map, mode and lineup. If an individual has no round-local exemplar, matching both teams' measured palettes allows recovery from a separated portrait in the other round. The output lists donor round and observation IDs.
* `--appearance` together with `--appearance-sha256` reuses the base native portrait search. Use the published `appearance-cache.json` and its receipt digest. The stage checks the original reconstruction, video, config and search implementation before reuse. It then applies the current donor and partial-portrait stages.
* `--transitions` accepts an optional JSON array of reviewed video displacements. Each record identifies the `asset_id`, `round_uid`, `player_uid`, exact adjacent `previous_video_ms` and `video_ms`, `evidence_id`, `source: "reviewed_video"`, `human_confirmed: true`, and `verified: true`. Specify `kind: "ability_displacement"` and `ability`, or `kind: "map_teleporter"` and `portal`. Review the departure, arrival and source of the displacement in the native clip before supplying a record. Automatic detection currently supports Omen's From the Shadows through a named ultimate-meter change, repeated distant native icon readings and a narrow two-location switch test. Chamber's Rendezvous requires a unique named Chamber HUD card, a persistent charge consumption and a corroborating native portrait relocation. On the registered Bind overview the two one-way portals can authorize a break without a HUD meter. The detector checks named observations around both ends, portrait similarity in the original video, life continuity, direction and the native frame of the switch. It records the portal, source observation IDs and similarity. For players entering as a group, the exporter searches both mouths around a teammate's evidenced crossing. It compares full and partial portraits to multiple separated, same-round observations, checks named context and requires simultaneous pixel changes at the two ends. The event retains the individual evidence and time bracket. Derived endpoint readings remain identity-ambiguous. A stack with insufficient evidence can leave a genuine crossing unrecognized.
* With the VOD dependencies installed, the exporter scans the opponent killfeed in the 16:9 observer HUD. Two separated readings of a unique roster name on the victim panel terminate the displayed position. A circular status icon on the victim panel exempts an ability-related banner from the death rule. The renderer labels confirmed feed deaths. The `life-events.json` receipt records native timestamps, OCR text and model digest. An unreadable layout can leave conditional routes visible. For a player who can return through an allied Sage or their own ability, sustained living HUD readings can reopen the track. Real resurrection timing requires separate video validation. The route stage records `ocr_unavailable` when running without the optional engine.
* Open `routes.html` locally. Select an individual, enable their uncertainty region, toggle positions conditional on the player still being alive, scrub the video, step by native frame, switch to the input reconstruction, or jump to a verified displacement. To share a local review time, append `#seconds=12.5&player=PLAYER_UID` to the page URL. The route and registered overview are embedded. Synchronized footage requires access to the original local video.
* `routes.json` is a derived `video-player-routes-1` sidecar in 0–100 plot coordinates. It contains ten stable slots per input PTS. The output directory is published after all files and its digest receipt have been written. Use a new destination for a new run.

## Reading a route

| Position source | Interpretation |
| --- | --- |
| `observed` | Retained source measurement with original evidence IDs. |
| `tracked` | Input visual tracking, repeated full or partial native portrait matches, or a compact unclaimed detector center. Check the method and identity status. |
| `group_shared` | A representative position for a visually supported group. Individual centers and identities can differ. |
| `interpolated` | Estimate between two compatible supports in the same continuous live interval. |
| `extrapolated` | Short one-sided hold. |
| `prior_only` | Long or weakly supported estimate, including a possible hidden teammate in a visible group. The uncertainty can cover the entire map. |
| null | No located state in this interval, or the player is dead. |

The recovering pass works in presentation time, splits known lives and invalid or cut intervals, and resolves one physical detector resource at most once per team subtraction. Native optical flow follows a rigid group of icon features from named measurements. A forward/backward check rejects drifting features, one-sided traces expire, and agreement between two measurements can bridge a partial occlusion. These routes keep ambiguous identity and retain their seed observation IDs. Partial portrait candidates compete with other identities and spatial alternatives. A coherent group can remain ambiguous on entry and exit. Where conflicting positions would exceed the normal-motion envelope, a weighted reachability solver keeps compatible supports and fills the intervening route. For an ambiguous prior close to a named teammate, a recent observation of both players can constrain their relative motion. This refinement preserves surrounding anchors, respects the speed limit and records the original estimate and supporting neighbor in `overlap_prior`. Its positional uncertainty includes the adjustment. Inspect `prior_to_motion_review` on a replaced position, `support` on an estimate, and `verified_displacement` on an accepted exceptional step. Recorded radii are heuristic and confidence is uncalibrated. Normal-speed smoothing can hide an unrecognized movement skill or draw a plausible but physically wrong path across a long gap. When the digest-registered overview agrees with named video observations, candidates far outside its footprint are excluded. For a gap with feasible endpoints, the solver can choose a speed-compatible detour on the 2D artwork. Such a detour remains an estimate. Dynamic barriers, height differences and the exact route taken behind cover can remain unresolved.

### Partial portraits inside a group

When a player's center depends on a weak prior near visible teammates or opponents, the exporter masks the other icons and compares the remaining pixels with named portrait examples from the registered video. At each possible center all roster candidates are scored on the same visible pixels. Competing identities and alternative locations must score lower. A median background from up to 31 registered frames provides a further check. At least seven pixels outside the foreground icon's center-error margin must differ from the background and fit the proposed portrait more closely. Repeated time-compatible readings can refine the route within a continuous living interval. Existing direct measurements remain fixed. If the larger mask removes individual evidence but multiple distinct nearby teammates still support a repeated cluster location, an existing prior can follow that group if a named video observation places the subject within 4.5 map-percentage units of one of those teammates within 12 seconds, without an intervening cut, death or discontinuity for either player. The supporting teammate and timestamp are recorded in `crowd_named_contacts`. The method remains `crowded_teammate_position_prior` with candidate identities. Insufficient texture, full concealment or conflicting matches can leave the original prior in place.

The exported `occluded-portraits.json` records proposed readings with native PTS, seed observation ID, visible pixel fraction, competitor margins and the candidate occluders. Applied states link back to these readings through `occluded_portrait_pts` and preserve their prior estimate in `before_occluded_portrait`. A reading keeps ambiguous identity. Interpolation between readings and a one-sided transition back to the previous prior have separate methods. The viewer can jump to a partially visible portrait. Its video panel can switch between the full broadcast and the registered native minimap crop during playback or frame stepping.

### Motion through a gap

For an uninterrupted gap bounded by visual positions, the exporter estimates entry and exit velocities from multiple named readings around each endpoint. It fits a cubic Hermite curve on the native frame times and limits its derivative to the ordinary movement speed. The original linear path is used when the velocity support is too remote, the curve leaves the registered map or its adjustment is negligible. The fit preserves direct positions and the source and identity status of every estimate.

A camera flash can trigger a broadcast-picture cut while the tactical minimap remains visible. Inside a round, the exporter rechecks cut-only gaps bracketed within 240 ms when the source still marks the layout and its registration valid. At each native timestamp it checks the calibrated map outline and independently matches at least three spatially separated colored portrait textures from both sides. A recognizable portrait that persists at both boundaries and disappears in the middle vetoes the join. Explicit invalidation evidence, missing registration and unbracketed footage remain barriers.

Accepted frames retain the original picture cut in `validity.source_picture_cut` and point to an `overlay_continuity` record with native timestamps, outline scores and portrait centers. Each recovered route must fit both boundary positions within the ordinary speed and surface constraints. Compatible individual matches use the measured centers. Other eligible players use a bracketed estimate. The exporter retains a prior and ambiguous identity when the endpoint identities lack measured support. Life states, original source files and existing positions are preserved.

At an open edge with support on one side, a short extrapolation fits velocity by time-weighted local regression. Motion that is consistent across observations persists longer than noisy or nearly stationary motion. If a nearby named teammate has moved with the subject and remains independently observed across the gap, the extrapolation blends the subject’s motion with that teammate’s measured displacement. The weight falls with separation and changes in relative position. Peer evidence excludes shared detections and cannot cross a cut, a life change or a discontinuous peer track. The estimate retains its original identity and position-source classification. The optional `teammate_motion` record lists the peer and the actual supporting observation timestamps. A neighboring death state prevents this continuation. Cuts, life changes and verified displacements split the fitting interval. Each applied estimate references a `motion_curves` record containing the supporting source timestamps. The existing map-surface check is applied when the registered artwork is available.

A map detail can look enough like a portrait to attract hundreds of matches. Before constructing routes, the exporter checks the original crop for each supported portrait against native frames in the same round where distinct named detections place that player elsewhere. A template is rejected only when the original texture repeatedly appears at its seed location for each of at least two distinct seed times. Players holding a position can keep their templates when these controls are unavailable. After rejection the exporter searches the surviving gallery for that player again and records recovered matches, seed locations and contradictory native timestamps in `portrait-controls.json`. The original detector readings remain available for route association.

When an active player lacks a portrait template, the exporter can learn one from native frames in which every other living roster member owns a distinct detection. The remaining center must be isolated. At least three time-separated crops must agree on portrait texture across different positions. A separate, uniquely named detection must confirm the proposed player's identity. The exporter then uses that texture to compare competing detector centers in each frame. An accepted track records its detector ID, supporting seed IDs and named confirmation in `team-centers.json`. These estimates retain ambiguous identity. A named detector reading and its dependent optical flow can be set aside when supported detections on both sides put the player beyond their reachable distance. The route retains the conflicting input and witness IDs. Human-confirmed readings and movement-segment boundaries take precedence.

## Camera gaps

The route stage uses the same optional `rapidocr_onnxruntime` installation as the killfeed reader. If it cannot verify the broadcast clock, missing frames retain their existing coverage status.

If the live broadcast temporarily omits the minimap for 1.5–10 seconds, the exporter can add a conditional position to a missing player time. It verifies the round label and advancing clock in the original video, including a buy-to-action clock reset. It searches the registered minimap on either side of the interruption for repeated named positions, including footage just before the exported action interval. A supported pair gives a speed-limited bridge, with a detour along the registered map artwork when available. A single measured endpoint supports a motion estimate or a hold. An existing prior at the return boundary can supply a whole-map-uncertainty guess when both measured endpoints are missing. A clock that first becomes readable during the gap supports only its verified suffix. Terminal gaps, known deaths, life-segment changes and verified movement breaks remain barriers.

These entries live in `player.camera_gap_estimate`. Its `position` is conditional on survival, its identity status is ambiguous, and its radius is an uncalibrated bound under the assumed motion. The ordinary `player.position` remains null on those frames. The viewer shows the estimates as dotted routes and breaks the trail at the return to registered footage. The receipt distinguishes `located`, `camera_gap_estimated` and `located_including_camera_estimates`. The accompanying `camera-gaps.json` records the clock samples and supporting endpoint times. The replay comparison includes a separate `native_camera_priors` table when aligned native snapshots are available.

When only one side of a camera interruption contains a named observation, the exporter estimates local velocity from at least three separate, consistent timestamps on that side. It projects forward from the last observation or backward from the first returning observation. Velocity decays toward zero. An unsupported direction, an excessive speed or a projected path crossing the registered background falls back to the endpoint hold. The support timestamps, velocity and decay time are recorded in `camera-gaps.json`. The uncertainty radius includes the displacement from the observed endpoint.

If two nearby teammates have distinct measured positions on both sides of the same interruption and stay together, their average displacement can also inform the estimate. Its weight decreases with distance from the target and disagreement between the teammates' velocities. The whole proposed curve must satisfy the registered map constraint. The report records the contributing teammate identities. The target retains its own ambiguous, conditional position.

A verified live clock can extend into the preceding second while the round label is fading in. This requires repeated clock readings in the same screen position and a countdown consistent with the subsequent jointly observed clock and round number. An unreadable sample, contradictory round, changed clock layout or reset ends the extension. The separate `clock_prefix` entries retain null for unread round numbers.

To measure the one-sided estimate, evaluate each readable native center twice, allowing subject observations only before or only after the specified horizon. Teammate observations are available outside the mask on both sides. The mask extends equally far on each side up to ten seconds in total, shortening the opposite side first. The report contains separate records for each direction, including the unchanged holds, and compares holding, individual motion and the estimate using available teammate evidence.

```sh
python -m src.vod_enrichment.trajectory_route_camera_benchmark \
  --reconstruction round/display-reconstruction.json --config map-config.json \
  --references readable-native-centers.json --horizon-ms 1500 3500 6000 \
  --output output/camera-edge-comparison.json
```

### Camera-boundary portrait models

Pass `--camera-models camera-models.json` to `trajectory_reconstruction routes` to read additional portraits before and after a clock-verified camera interruption. The exporter uses this evidence when a player lacks a repeated, named endpoint. The manifest names local weights, with paths relative to the manifest, and an optional PyTorch device.

```json
{
  "detector": {"weights": "centers.pt", "model_sha256": "<center SHA-256>"},
  "portraits": {"weights": "portraits.ts", "model_sha256": "<TorchScript SHA-256>"},
  "device": "cpu"
}
```

The center detector uses the Stage 1 Ultralytics inference settings. A measured native portrait crop, 1.1 times the registered diameter, is converted to RGB, resized once with Pillow bilinear interpolation, and scaled to a float tensor of shape `[N,3,128,128]` in [0,1]. The TorchScript module returns three tensors in order: agent logits in metadata order, one readability logit per crop, and red/teal logits. Its embedded `metadata.json` supplies `format: "route-camera-portraits-v1"`, ordered `agents`, `colors: ["red","teal"]`, and the original `agent_sha256` and `color_sha256`. The optional reader requires PyTorch, Ultralytics and the existing RapidOCR clock reader.

At each timestamp, two other named portraits must support the target team's agent/color mapping and agree with the round palette. Duplicate identity candidates are discarded. Two position readings at different native times must agree within the movement bound and the same life segment. When nearby circles each have their own distinct named owner, the reader can use their shared region with an independently located endpoint across the gap. Its report retains the people involved, measured centers, scores, native timestamps and region radius. The viewer marks this as an ambiguous camera estimate. Ordinary observed positions take precedence.

### Repeated portraits during ordinary play

The same optional model manifest also supplies a fallback for players with no usable round portrait gallery. At accepted native detector centers the exporter checks the agent and team color against the map roster. A round palette requires repeated readings of individually named peers on both teams. A missing player cannot contribute votes to their own palette.

A low single-frame readability score can coexist with a stable agent classification. The exporter keeps the readability score and looks for one isolated candidate for that agent and color. To contribute to a route, at least three readings must span 350 ms, move across different pixels, and follow a speed-compatible path within a continuous life and camera segment. The result is a tracked location with ambiguous identity. Shared centers, same-frame competitors and centers already claimed by named players stay excluded. A machine seed can be disputed by physically incompatible track evidence on both sides. The original seed remains in the reconstruction. Reviewed human positions retain precedence.

The sequence reads, model scores, detection IDs and palette witnesses are in `team-centers.json` under `portrait_sequences`. The map viewer identifies accepted positions as `repeated_detector_portrait`.

### Optional historical movement prior

For a long gap with measured positions on both sides, an optional map-specific model can refine the route between the two observations. Build it once from other series on the same map. Supply the replay map IDs explicitly and keep the resulting model with the local export artifacts.

```sh
python -m src.vod_enrichment.trajectory_route_prior_training \
  --replay-repo REPLAY_REPOSITORY --map-id MAP_ID_1 MAP_ID_2 MAP_ID_3 \
  --output output/map-route-prior.npz
python -m src.vod_enrichment.trajectory_reconstruction routes --pipeline legacy \
  --config map-config.json --reconstruction round/display-reconstruction.json \
  --route-prior output/map-route-prior.npz --output output/round-with-prior
```

Training samples living movement in 4–10 second windows and stores mean deviations from a straight line at seven intermediate times. Each origin/destination bin requires at least three distinct series. Each series has equal weight within its bin. At inference the registered map must match and the target series must be absent from training, including sibling maps. Routes with poor endpoint matches, inconsistent historical movement, excessive speed or increased deviation from the traversable artwork receive little or no correction.

The estimator can refine intervals filled by long-gap or nearby-teammate estimates, and clock-verified camera interruptions with both endpoints visible. The route retains the measured endpoints, player identity status and position source. Ordinary estimates record their previous method and any increase in uncertainty. Camera estimates retain the survival condition. The model digest and training map IDs appear in `routes.json`. The ordinary spans appear under `historical_route_prior.spans` and the camera spans in `camera-gaps.json`. The historical model estimates typical movement and cannot resolve an incorrect endpoint identity.

### Motion between measured endpoints

The exporter uses motion measured outside a gap to estimate how a player enters and leaves it. Three distinct native timestamps spanning at least 250 ms are required on each side that supplies a velocity. A shared portrait can bound an endpoint region. Only individually supported positions supply velocity, and an ambiguous optical-flow track must trace back to the same detector observation.

For an existing path, the solver first adjusts the rate of progress along it. It then integrates the difference between observed velocity and path direction with a decaying influence. The correction vanishes at both endpoints. This can recover a turn even when the endpoints coincide. The exporter limits speed and checks the proposed path against registered map artwork when available. When a correction fails those checks it reduces the change or keeps the earlier estimate.

For ordinary intervals, the solver operates on existing estimates between measured or shared positions within a continuous life segment. It keeps source and identity labels, expands the uncertainty radius by the displacement, and records supporting native timestamps in `velocity_bridges`. For clock-verified camera interruptions, `camera-gaps.json` records the fit alongside its endpoint evidence. The positions remain conditional on survival.

## Evaluation

Freeze each video-only export before comparing to external positions. Use the source map's catalog, its alignment and the same map round. A previously measured HUD-clock correction can be supplied separately.

```sh
python -m src.vod_enrichment.trajectory_route_benchmark \
  --before round/display-reconstruction.json --run output/round-routes \
  --replay-repo REPLAY_REPOSITORY --alignment map-alignment.json --round 2 \
  --references readable-native-centers.json --native-clock map-native-clock.json \
  --output round-comparison.json
```

The comparison uses exact native timestamps for visible, named review centers. It compares video and linearly interpolated RIB positions on the shared evaluable cells, and reports each method's full denominator. The RIB interpolation requires adjacent snapshots no more than 1.5 seconds apart within a living segment. The `human_raw_paired` table also compares against positions from raw snapshots regardless of the replay life flag. It retains an interval limit of 1.5 seconds and omits conflicting simultaneous positions. This exposes cases where a replay continues to record movement after a death or revival that its life timeline represents differently. A separate table compares original, unresampled RIB action snapshots with the nearest native frame within 20 ms. Runs where another UID fits better are disagreement flags for video review. Report configured and HUD-adjusted alignments, data provenance, sample sizes, missingness, severe occlusions and the non-dead / unknown-life denominator. A speed-compliant rendered path or agreement with 1 Hz RIB samples alone cannot establish individual identity throughout an occlusion.

To compare gap models, mask an interval around each readable reference and estimate its position using only named video observations outside the mask.

```sh
python -m src.vod_enrichment.trajectory_route_gap_benchmark \
  --routes output/round-routes/routes.json --references readable-native-centers.json \
  --mask-ms 400 800 1600 3200 --output masked-gap-comparison.json
```

The report counts requested and evaluable cases. It compares a straight-line bridge with the motion curve, and a fixed endpoint with forward-only and backward-only estimates. Each single-sided score requires an anchor within 1.5 seconds on the evaluated side. An opposite-side anchor is optional. The subject’s detections inside the mask are excluded. Independently observed teammate motion remains available, as in the offline exporter. Multiple masks of one reference are correlated. This diagnostic tests missing-position geometry. The full export and natural occlusions require separate comparisons.

To compare longer gaps, the following evaluation withholds the subject's detections around each readable native position. Each reference is assigned a repeatable offset within the mask. The three variants use identical endpoints and map artwork. The report gives the number reaching both endpoints, the previous path, the timing-only change, and the full velocity-conditioned path. A missing endpoint excludes that case from all three scores.

```sh
python -m src.vod_enrichment.trajectory_route_bridge_benchmark \
  --reconstruction round/display-reconstruction.json --config map-config.json \
  --references readable-native-centers.json --mask-ms 3000 7000 10000 \
  --output masked-long-gaps.json
```

Pass the same optional `--route-prior` as in export. Multiple masks of one reference are correlated. Evaluate coverage, natural camera gaps and unmasked identity separately.

### Native observations in an empty route segment

The default native-position pipeline collects portrait-confirmed detector centers before solving
each round. The solver and the subsequent pixel-motion pass reuse these measurements. A valid life
segment with no existing positions can start from two distinct, reachable detector observations
of one player. Only the measured instants are marked observed. Intervening frames use the ordinary
route interpolation rules. Single-sided estimates retain uncertain identity and extend at most
two seconds beyond the outer measurements. A cut, death, or verified displacement separates the
supporting observations.

### Experimental native center recheck

Pass `--center-recheck-models models.json` to the routes command to inspect unclaimed detector
centers and nearby competing candidates. The manifest supplies `detector.weights` relative to its directory,
`detector.model_sha256` and an optional `device`. The exporter crops at the registered avatar size
and places the original pixels back on a neutral minimap-sized canvas before running the detector.
It records each result in `center-rechecks.json`. The video reader verifies the requested timestamps.

A centered response provides position evidence. To attach a player, the exporter also requires
named observations on both sides in the same uninterrupted life segment, a unique match and a
reachable step to each adjacent frame. Inspect `existing_owners` and `assigned_uid` to distinguish
previous ownership from an assignment made by this experiment. Unassigned detections remain
available in the evidence file. The default export leaves this experiment disabled.


## Death locations

The normal `trajectory_reconstruction routes` export writes one record per supported death to
`routes.json` under `death_events` and to `death-events.json`. The receipt includes the
sidecar digest. Join `player_uid` to the round roster for the player name and team.
Coordinates use the same 0–100 map as the route. The replay's 阵亡回放 selector seeks
to a named casualty. Crosses remain visible during that dead interval; a revival
ends the display and permits a subsequent death for the same player. Position evidence
for each death is limited to the frames from `search_from_ms` (the start of the clip
or the first frame after the previous dead interval) through `dead_through_ms`.
When a live opponent kill banner repeatedly shows a clear victim name that cannot
be uniquely bound to the match roster, the export pauses before publishing routes.
The sibling file `<output>.alias-review.json` records the round, roster, OCR text,
native video timestamps and witnesses. Check the original banner and roster,
resolve the confirmed alias in `hud_sources.json`, then rerun the same command.
A successful export writes its usual receipt. The sidecar records the earlier failed scan.

The killfeed scan also reads the final registered frame. A victim name already
visible on it can be confirmed by the same banner immediately after the clip.
The event timestamp stays inside the clip, and the export retains the actual
confirmation timestamp. Only the minimap supplies position evidence. A brief
unknown HUD life ID can retain a recent named minimap observation within the
same continuous track. Cuts, explicit track breaks, deaths and different known
life IDs bound that search.

* `video_ms` is the first named killfeed reading or the first dead HUD state in a sustained
  alive-to-dead transition. `confirmed_ms` retains the later confirming reading.
  A short continuous unknown HUD interval can bracket the transition. When both
  sources are present, the earlier boundary supplies the time. `hud_boundary`
  preserves last alive, first dead and confirmation times; `killfeed_first_ms`
  and `identity_source` retain the independent name evidence.
  These are native video presentation times. A clip beginning with a dead player alone
  supplies insufficient evidence to time the death.
* `observed_death_marker` uses a newly appearing team-coloured X seen at multiple
  sample times in a registered minimap. `marker.position` is the measured graphic center.
  When the last assigned living center is covered by the mark within 650 ms,
  `position` retains the portrait location and `position_basis` is
  `last_portrait_confirmed_by_cross`. Otherwise it uses `cross_center`.
  Its `last_absent_ms` and `first_seen_ms` bracket its sampled appearance, and
  `confirmed_ms` in the marker identifies a subsequent visual witness.
  A faint early X can be confirmed after nearby players move. The exporter
  requires the same location in at least three later clear readings spanning
  300 ms, with uninterrupted minimap registration. A subsequent same-team
  casualty or a new life ends the search. The marker records `late_witness_ms`
  when it uses this evidence. A graphic can appear after the in-game kill.
* `observed_portrait_transition` measures the last living portrait center in a
  continuous series of native minimap frames. A recent player position selects
  the search region. The exporter checks preceding portrait matches, subsequent
  disappearance and the emergence of a team-coloured casualty glyph. The
  `transition` object records both pixel centers and the witness timestamps.
  A cross first seen more than 250 ms after portrait loss must overlap the
  departing portrait's footprint, including across a registered shot boundary.
  A candidate must be reachable from the independently assigned player position.
  A cross must lack earlier repeated appearances at that site. When the search
  starts from a weaker location hint, it must also persist through the death timestamp.
  Competing locations can leave the result unresolved. Each side of a broadcast
  cut is examined separately. When both shots retain the registered minimap,
  matching map edges in three surrounding quadrants and a persistent new glyph
  can verify a transition across a short shot boundary.
  When a lone cross has no recent named observation and conflicts with the route,
  a distinct, verified portrait disappearance within half an icon of the search
  location can supply the endpoint. The event preserves the displaced cross in
  `alternative_marker` for review.
* `shared_death_area` retains the common region and the other candidate victim UIDs
  when simultaneous nearby teammates can claim the same cross or disappearing portrait.
* `occluded_marker_area` records the nearby footprint of one or more competing new minimap marks
  when a victim with ambiguous identity overlaps a visually tracked teammate.
  The event retains the candidate marks, nearby player UIDs and a radius
  covering their footprints. This region is excluded from individual route anchoring.
* `last_seen_estimate` preserves a recent assigned observed or tracked position, its
  original timestamp and a motion-based uncertainty radius. V2 reads the named
  position from the trajectory solved before adding any casualty observations. A
  terminal track that jumps beyond reach from the recent named living portrait
  yields to that earlier observation, including across a registered shot cut.
  When a portrait departure precedes separate living HUD readings and a later
  glyph cannot be tied to that departure, the origin is retained as evidence
  without a death estimate. New markers remain available for review.
  A last-seen estimate is also withheld when it overlaps a nearby-in-time
  marker already attributed to an opponent.
  In either case, V2 can assign a new cross when consecutive native detections
  identify a same-team portrait at its center, with at least two strong identity
  readings and a verified disappearance as the cross appears.
  An unresolved event has
  `location_source: unknown` and a null position.

A distinct cross or a measured portrait disappearance can anchor interpolation through a short, reachable gap at the
end of the victim's living route. Dead player frames retain empty route positions.
For a departing tracked portrait with exactly two candidate identities, an observed
death and a subsequent named living portrait can resolve the surviving teammate.
The frame records the original candidates and the later observation IDs in
`death_identity_support`. Shared regions and last-seen estimates cannot make this
assignment. `anchored_frames` and `resolved_survivor_frames` count these changes per event.
