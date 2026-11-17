# Adaptive supplementary vision scheduling

`src.vod_enrichment.trajectory_adaptive_schedule` selects supplementary vision
intervals from frozen reconstruction evidence. It accepts no reference labels.
The same rules apply to every player, map and timestamp. Its manifest records
the policy and input hashes before evaluation.

Triggers include unsupported priors, same-segment anchor failures,
forward/backward disagreement, constraint conflict, source jumps measured in
avatar diameters per elapsed second, and persistent missing, unassigned or
weakly supported positions. Source jumps trigger investigation; they do not
establish that a movement was impossible. Group membership remains uncertain.
Jump distances use the full inverse homography in pixel space. Legacy
rectangle scaling requires an explicit `registration.legacy_rect_only` flag;
missing or singular homographies are otherwise rejected.

Each triggered interval receives two seconds of context. Context stops at
round, life-segment, death, cut and invalid-view boundaries. Entirely unknown
life segments can be searched conditionally. Overlapping decoding windows are
merged, while `action_ranges` retain each player's life boundaries and reasons.
There is no top-k limit. Every triggering interval is retained.

`native_pts` contains existing valid native timestamps. `detection_native_pts`
selects existing timestamps on a 15 fps cadence, without inventing timestamps.
The repair consumer must preserve the complete baseline timeline and roster;
the manifest does not authorize deleting unsampled cells or extending repair
across a player's life boundary. Supplementary evidence does not prove an
individual identity within an overlap group.

`--expand-missing-anchors` produces a separate expanded search manifest. It
searches toward reliable before/after anchors in the same life segment, or the
segment boundary where an anchor is absent. Initial supplementary evidence
should be processed first; rerun expanded search only when anchors are still
unavailable. Unsupported repaired positions must remain unknown.

`src.vod_enrichment.trajectory_experiment_audit` evaluates the frozen output on
every fixed reference cell, including ambiguous group/prior representatives.
Missing estimates count as threshold failures. Full-denominator mean, P95 and
maximum are unavailable when any cell is missing. Finite-only metrics and the
finite-paired subset are reported separately so abstention cannot appear as
an overall accuracy gain. Existing exposed development labels are not blind
acceptance or continuous identity-switch gold.

Example (use local, ignored artifact directories):

```powershell
python -m src.vod_enrichment.trajectory_adaptive_schedule --baseline-root <baseline> --config <config.json> --out <fresh-manifest.json>
python -m src.vod_enrichment.trajectory_experiment_audit --before-root <baseline> --after-root <frozen-repair> --reference <fixed-references.json> --windows <fresh-manifest.json> --out <fresh-evaluation.json>
```
