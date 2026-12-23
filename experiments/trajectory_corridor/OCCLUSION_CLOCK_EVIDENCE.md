# Offline occlusion and event evidence

These functions are opt-in diagnostics. They leave observations, life states, identity decisions, and the current snapshot clock unchanged. Run them before opening any coordinate labels. Use the same validated raw capture, route, source configuration and named killfeed throughout a round.

## Occlusion review

`occlusion_evidence.proposals(raw, route, source)` returns player windows with `player_uid`, `start_ms`, `end_ms`, `reason`, optional `guide`, and a list of proposed `video_ms` and `position` pairs. Only the listed native PTS have hypotheses. The window is an evidence interval and may include unobserved endpoints.

* `moving_overlap` requires a tracked teammate near both identity anchors, a nearby group across most of the interval and repeated partial portrait support near the return. A speed-limited group path replaces the stale prior together with its expired continuation. A hidden teleport cannot be ruled out by these signals alone.
* `stationary_overlap` covers an initially unsupported identity with visual support at both ends and a stable nearby teammate. Only frames with positive life evidence get a proposal.
* `unclaimed_team_track` follows a team-coloured detection unclaimed by living teammates before a death. It needs repeated identity votes across the transition and stops at a gap in support.
* `crowded_hud_return` checks for a brief detour to a dense detection cluster followed by a return to the original group. It excludes teleport-capable agents.

All hypotheses are for review. Keep existing coordinates where independently generated candidates disagree for the same player and PTS. Do not feed a proposed coordinate back into the detector or subsequent proposal generation.

## Event timing

`clock_evidence.adjust(raw, feed, rnd, receipt)` accepts the calibrated receipt from `compare_snapshot_timing` or just its timing fields. It preserves available clock fits and any prior event window. On a rejection caused by repeated killfeed reports, `repeated_banner_window` tests first named reports against sustained, independent portrait losses. It accepts only the event interval spanned by those losses. The event offset and the snapshot sampling delay have different meanings.

`plant_edges(pts, yellow, timer)` expects a continuous, live, roughly 2.4-second native 720p clip around a candidate plant. For the measured layout, count bright timer pixels with all channels above 165 in the half-open rectangle x=[615,666), y=[17,44). In a 21 by 21 crop around the stable pre-plant yellow marker, count pixels where red and green exceed 165, blue is below 115 and the red-green difference is below 60 in absolute value. Pass integer counts in chronological order with PTS in milliseconds. Recheck both regions on other layouts.

Each indicator needs a bright plateau followed by sustained absence. A small yellow rebound is allowed. Only intersecting transition brackets yield a timestamp. Retain disagreements for review and do not calibrate later snapshots with a plant edge.

## Evaluation

Freeze all time and position hypotheses before pairing against original snapshot timestamps. Report the calibrated route and mirrored-bracket baseline separately. Keep missing points in the accuracy denominator. Compute distance quantiles on available points, and report their coverage. For paired clock comparisons use only common player and replay-time keys and report excluded counts. Test sensitivity to clock offsets separately from nominal timing.
