# Reviewing positions from a V2 recording

Run the reviewer from the checkout that contains the map artwork and the recovery code. Use the exact source configuration supplied to the original V2 run.

```sh
python -m experiments.trajectory_corridor.recovery_review runs/round-01 recordings.json review/round-01.json
```

Use a full observer minimap. Team-restricted captures are rejected. Portrait votes respect the original V2 per-player and observer exclusions. A possible relocation overlapping the proposed path disqualifies the corresponding support even if the landing occurs later.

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

Use a fresh output path. Freeze the review before opening replay coordinates. Score the same eligible player snapshots before and after applying it. Report losses, missing points and severe errors alongside gains. Use independent series for evaluation, and keep the separate countdown check in the paired scorer when timer evidence is available.
