# Local alternatives at two-player overlaps

Run the opt-in proposal function `resolve_local_overlaps(raw, routes, surface=surface)`
after the V2 video output has applied its withdrawal policies. The function
returns a diagnostic record without modifying the baseline. All entries of
`proposals` sharing a `window_id` are a single transaction. On a conflict
reject the whole window. Each entry identifies an exact native `video_ms`,
the target `player_uid` and the full proposed `replacement` slot.

A seed requires reciprocal candidates, two living teammates and ambiguous
native observations within five plot units. A window lasts at most 1.2 seconds
between two clean pairs of assigned observations. All intermediate observations
must align and the view and life interval must stay valid. Third players in
the neighborhood disqualify a window. Shared centers remain shared.

A two-state dynamic program compares the original and swapped ownership of
each eligible pair. The cost uses a speed-normalized step, a deviation from
the line between anchors and a term for portrait evidence if available.
A strong existing portrait locks the assignment. Keep the best two paths to
check the margin. The margin and costs are experimental heuristics. Replacement
slots retain ambiguous identity, preserve the original player's HUD information
and propagate the new observation IDs through short interpolation spans.
When V2 used a map surface, supply that surface to authorize a changed path.

## Paired evaluation

Run from the repository root with one directory per round. Provide
`receipt.json`, `routes.json`, the matching source config and `review.json` in
each directory. An optional `raw.json` requires its SHA-256 in the receipt.

```sh
python -m experiments.trajectory_overlap.paired frozen-rounds scores.json
```

The command compares in-memory proposals on the same reviewed frames and
records the baseline and review hashes. It does not load a map surface, so
map-constrained exports may abstain. When raw data is absent it cannot apply
additional visual votes. Use a fresh destination. Counts for unbracketed
seeds concern individual pair observations, while other reasons count
deduplicated windows. Unchanged aggregate scores alone cannot validate
identities. Check how many windows changed and whether those windows have
independent named reviews.
