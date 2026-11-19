# Whole-round video/RIB consistency comparison

The read-only `trajectory_rib_comparison` CLI compares frozen original and
candidate video reconstructions with an existing RIB replay and round alignment.
It never changes predictions, fits alignment to minimize position differences,
or changes a player's identity according to nearest replay position.

Bind all ten players uniquely by case-insensitive name and exact agent, then
verify team consistency. Convert raw RIB coordinates using the existing map
bounds/axis/inset adapter. Subtract the round's `freezetimeEndT` from replay
timestamps, map action time through the configured live alignment segments, and
select a native video frame within 20 ms. Score original alive RIB snapshots,
not interpolated references. Report missing video positions in the full snapshot
denominator; averages apply only to scored pairs. Keep prior-only and shared
representatives visible in separate source summaries.

The alternative-identity diagnostic compares a video point to other players'
contemporaneous RIB positions. It flags at least three consecutive samples over
1.8 seconds when another player is within three plot units, the intended player
is more than three away, and the distance advantage exceeds two. Other-player
positions may interpolate only within one uninterrupted life between snapshots
no more than 1.5 seconds apart;
this diagnostic does not establish a real identity switch. Group-shared points
can naturally be nearer one member and must be inspected with their ambiguity.

The CLI verifies the video asset, map and selected round, including the series
and map number of a canonical RIB replay path. It freezes hashes before opening
references, rechecks them afterward and publishes the complete output directory
only after the checks pass.
It also reports global time shifts from -1500 to +1500 ms in 250 ms steps. These
are sensitivity diagnostics, not a fitted replacement alignment. Coverage may
vary by shift; use identical common cells for cross-shift numerical comparisons.
Run `python -m src.vod_enrichment.trajectory_rib_comparison --help` for arguments.

## Development run: Split, 270-m1, round 13

The existing native reconstruction includes the full 66.304-second action and
round-outro interval. It has 4,245 frames including roughly 4.5 seconds before
action start. The candidate only adds CoTracker corrections in two four-second
windows; this comparison is not a fresh full-round CoTracker inference run.

| Metric | Original | Candidate |
| --- | ---: | ---: |
| Alive RIB reference snapshots | 561 | 561 |
| Scored native-video pairs | 560 | 560 |
| Mean plot-coordinate difference | 1.6093 | 1.5821 |
| Median | 0.7310 | 0.7390 |
| P95 | 7.8126 | 7.7653 |
| Maximum | 32.6970 | 32.6970 |
| Within three / all reference snapshots | 492/561 | 494/561 |

The one missing point occurs during the invalid video layout at the round's end.
All 125 observed and 211 interpolated reference pairs are within three units.
Of 66 scored candidate differences above three, 59 are group-shared, six are
prior-only and one is tracked. The largest difference is an unchanged early
prior-only estimate.

Two sustained alternative-player signals occur for Asuna at action 9.304-13.304
seconds and Vora at 30.306-35.307 seconds, both nearer bang. All eleven affected
reference cells were already `group_shared` / `ambiguous`, with identical
original/candidate coordinates. They therefore do not prove a confirmed-identity
swap or a regression introduced by this refinement.

The alignment remains `coarse_index_only` with 1500 ms uncertainty and candidate
spatial registration. The broadcast clock and score transition corroborate the
round, not exact event synchronization. On the same 555 cells valid at every
tested time shift, candidate means range from 1.2358 to 3.2327. Do not present
the minimum as calibrated accuracy. No independent continuous identity or
frame-level positional acceptance follows from this development comparison.

Ten comparator tests pass. Local review artifacts include full-round interactive
playback, player/version selection, four exact-native-frame cases, clock captures,
fixed-cell time sensitivity, and immutable input/output receipts. No media or
generated comparison artifacts are published with the source.
