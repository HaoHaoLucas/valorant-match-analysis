# Continuous native video routes

Run the offline route stage after producing a registered, native reconstruction with ten roster UIDs. It uses the native video and the existing reconstruction as inputs. It initializes portraits automatically from separated named observations. The route stage reads no reference labels or RIB positions. A reconstruction made with an assisted roster retains its original input mode.

```sh
python -m src.vod_enrichment.trajectory_reconstruction routes \
  --reconstruction round/display-reconstruction.json --config video-config.json \
  --observations round/video-evidence.json --output output/round-routes
```

For a multi-round reconstruction the same command without separate per-round evidence exports a map index and one directory per round. Use `--round-uid` when supplying individual-round evidence or processing one selected round.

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

At an open edge with support on one side, a short extrapolation fits velocity by time-weighted local regression. Motion that is consistent across observations persists longer than noisy or nearly stationary motion. If a nearby named teammate has moved with the subject and remains independently observed across the gap, the extrapolation blends the subject’s motion with that teammate’s measured displacement. The weight falls with separation and changes in relative position. Peer evidence excludes shared detections and cannot cross a cut, a life change or a discontinuous peer track. The estimate retains its original identity and position-source classification. The optional `teammate_motion` record lists the peer and the actual supporting observation timestamps. A neighboring death state prevents this continuation. Cuts, life changes and verified displacements split the fitting interval. Each applied estimate references a `motion_curves` record containing the supporting source timestamps. The existing map-surface check is applied when the registered artwork is available.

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
