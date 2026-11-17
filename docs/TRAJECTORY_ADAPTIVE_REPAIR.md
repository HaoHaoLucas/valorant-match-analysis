# Adaptive trajectory repair

## Supplementary vision scheduling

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

`--stage2-residual` applies the same rules to every residual output slot, with
every non-dead null position triggering immediately. It expands the search and
treats a missing life-segment ID as absent information: missing IDs retain the
last known ID, and first initialization does not imply death. Distinct non-null
IDs and actual death, revival, cut, invalid view and round boundaries remain
barriers. Earlier unknown positions remain conditional on survival. This option
accepts no gold labels and must not be limited to examples selected in an
evaluation report. Existing hashed raw vision can be reused; regenerated window
sampling timestamps do not require rerunning already decoded evidence.

`src.vod_enrichment.trajectory_experiment_audit` evaluates the frozen output on
every fixed reference cell, including ambiguous group/prior representatives.
Missing estimates count as threshold failures. Full-denominator mean, P95 and
maximum are unavailable when any cell is missing. Finite-only metrics and the
finite-paired subset are reported separately so abstention cannot appear as
an overall accuracy gain. Existing exposed development labels are not blind
acceptance or continuous identity-switch gold.

## Native visual repair

`trajectory_adaptive_repair` consumes generic trigger windows and raw
`classify_frame` observation/classification/binding records. The policy applies
to every map, player and timestamp. Evaluation references are not inputs.

The existing identity gates use 200 ms bins and at least two distinct crop
hashes in two bins. Anchors require unique simultaneous identities, valid
native geometry, and matching life/view scopes. Original and fresh copies of
the same image count once. Conflicting uses of one pixel resource are rejected.
Visibility does not establish life state; unknown-life positions are explicitly
conditional. Cuts, deaths, revivals and changed life segments block support.
Acquiring the first life ID and missing life IDs are not death boundaries;
changes between two known IDs are. An unknown life reading does not revive a
previously dead player. The gap helper and anonymous tracking use this same
scope policy. Trigger action intervals include their start and exclude their end.

Fresh direct native observations can repair triggered weak estimates. Between
reliable anchors, interpolation requires a bracket of at most two seconds and
motion of at most 18 plot percent per second. Filled positions never become
visual anchors. Distant identity evidence cannot locate a hidden path.

Reliable assigned baseline observations and verified tracking are preserved,
including when a trigger requests investigation; this stage does not adjudicate
conflicting strong baseline observations. Unresolved bounded estimates and
credible shared regions retain their existing uncertainty and provenance.
Only an explicit no-anchor, full-map placeholder with no independent prior or
group evidence becomes a null position with a diagnostic previous coordinate.
Null positions retain the player record, have no source, and are not
conditional-alive positions. They count as missing in evaluation.

The CLI writes hash receipts before repair, supports completed-round resume,
and rejects changed frozen policy, code, inputs or predictions. Canonical files
retain evidence IDs; display files retain compact reasons, anchor timestamps,
source transitions and a canonical evidence pointer. Validation checks the full
schema and ten player records separately from coordinate completeness.
Frozen raw observations can be reused across a changed window schedule by map,
round and exact native PTS after verifying the original launch, source/config
and output hashes. The receipt reports actual sampled coverage; reused data is
never presented as new inference.

The optional roster-completion provider uses real detector centers with an
identity deduced from a validated multi-frame ten-player constraint. Its raw
contract is recomputed before integration, and its source remains distinct from
direct classification. Machine assignment does not mean human confirmation.

Dual-root tracking requires two genuine same-scope identity roots and verified
path agreement and return consistency. Roots from direct pixels and validated
roster completion retain separate source contracts. Continuation points never
become new identity anchors. Resampling between supported samples is limited to
250 ms on the same path and root set; output remains a model estimate. Agreement
between paths is not a claim of statistical independence or calibrated accuracy.

An optional same-scope prior fills only null positions from existing genuine
visual anchors. Short one-sided hints are extrapolated; longer hints remain
`prior_only` with an expanding uncalibrated region. Existing bounded baseline
estimates retain their uncertainty when new visual or tracking evidence cannot
resolve them. Such priors are counted separately from visually recovered points.

The older gap helper retains its legacy coordinate-complete default for existing
callers. Its explicit `unsupported_policy='unresolved'` mode removes the map
center fallback and requires callers to use `validate_reconstruction`; the
separate `validate_complete_reconstruction` gate still rejects missing points.
The experimental repair does not change the default reconstruction pipeline.

## Run order

Keep each stage in a separate local artifact directory. Freeze the scheduler
manifest before collecting new vision; freeze all repaired round outputs before
opening evaluation references. The visual runner records launch-time source and
model hashes and keeps every raw candidate, including rejected bindings.

```powershell
python -m src.vod_enrichment.trajectory_adaptive_schedule --baseline-root <baseline> --config <config.json> --out <manifest.json>
python -m src.vod_enrichment.trajectory_adaptive_vision --manifest <manifest.json> --current-run <original-run> --output <dense-output>
python -m src.vod_enrichment.trajectory_adaptive_repair --manifest <manifest.json> --vision-summary <dense-output/summary.json> --config <config.json> --original-run <original-run> --output <repaired-output>
python -m src.vod_enrichment.trajectory_experiment_audit --before-root <baseline> --after-root <repaired-output> --reference <fixed-references.json> --windows <manifest.json> --out <evaluation.json>
```

Check `summary.json` for `stage: predictions_frozen` and all expected rounds
before evaluation. A partial resume is not a complete result. Browser validation
must retain ten records per frame while distinguishing located, dead, and
unresolved players; it must not require a fabricated coordinate for every slot.

For a second pass, schedule the remaining uncertain intervals with
`--stage2-residual`. Reuse frozen dense observations with `--reuse-manifest`
rather than rerunning the detector merely because the sampling phase changed.
`--baseline-root` identifies the frozen parent reconstruction.

Optional providers run separately and retain their raw evidence:

```powershell
python -m src.vod_enrichment.trajectory_roster_completion --manifest <residual-manifest.json> --vision-summary <dense-output/summary.json> --out <roster-candidates.json>
python -m src.vod_enrichment.trajectory_adaptive_tracking --manifest <residual-manifest.json> --vision-summary <dense-output/summary.json> --original-run <original-run> --checkpoint <scaled_offline.pth> --source-root <co-tracker-source> --rooted --output <rooted-output>
python -m src.vod_enrichment.trajectory_adaptive_tracking --manifest <residual-manifest.json> --vision-summary <dense-output/summary.json> --original-run <original-run> --checkpoint <scaled_offline.pth> --source-root <co-tracker-source> --high-risk --output <risk-output>
```

The rooted pass searches the same valid life/view scope for two genuine roots
and can track backward from later identity evidence. It does not require new
identity observations in every short tracking chunk. The finite-risk pass
selects existing priors and explicit evidence conflicts, not large reference
errors. Failed visibility, return consistency and UID conflict checks remain
rejections. Planned coverage and emitted model samples are not recovered-cell
or accuracy counts.

To fuse these providers, pass `--roster-provider <roster-candidates.json>` and
repeat `--tracking-summary <provider-output/summary.json>` for the independent
tracking runs. `--supported-priors` additionally permits explicitly labeled
same-scope anchor priors for otherwise null positions. Preserve a new output
directory and rerun the fixed-reference evaluator only after the final summary
reports `predictions_frozen`.

## Resolving competing identity candidates

The experimental collision resolver uses raw detector and identity evidence,
not the previously rejected binding alone. A weak duplicate identity claim
must not automatically remove a well-supported player center. Candidates still
pass the existing geometry, readability, roster and independent team-binding
gates; an unrelated rejection cannot be bypassed by this resolver.

Repeated sparse/dense observations of the same physical center are deduplicated
before comparing candidates. Only independently supported, originally
unambiguous raw observations can provide temporal roots. A selected winner never
becomes a new root for resolving another collision. Roots must bracket the
candidate in the same round, life and valid-view scope. Estimated trajectories
and evaluation references are not identity evidence.

Selection combines detector reliability, identity consistency and disagreement
with the before/after roots. Both sufficient absolute support and separation
from competing candidates are required. Missing roots, contradictory evidence
and close alternatives retain ambiguity. The audit preserves candidate IDs,
raw scores, root evidence, residuals and rejection reasons. Scores and margins
are disclosed heuristics, not calibrated probabilities.

The initial policy requires detector score at least 0.75 and an independent
before/after bracket no longer than two seconds. The combined score weights
motion agreement at 0.60, detector score at 0.25 and identity score at 0.15.
Competing physical candidates require both a score margin of at least 0.15 and
a residual advantage of at least 0.5 plot-coordinate units. Physical duplicates
have a separate deduplication decision; they still require supporting evidence.
The frozen audit records these settings before reference evaluation.

This is an offline, opt-in repair. Single-frame calls without temporal context
remain conservative. Existing frozen raw inputs and earlier outputs are not
rewritten. Output at an unsampled native timestamp may still be interpolation
between newly recovered observations; its source must not be changed to
`observed`. Unknown life state remains separate from assigned identity.

Enable it with `trajectory_adaptive_repair --resolve-identity-collisions` or
`resolve_identity_collisions: true` in the offline compact replay configuration.
Use a new output directory. Each repaired round writes `identity-conflicts.json`
with a SHA recorded in its repair audit. The frozen policy includes the collision
settings. Previously generated tracking samples retain their original root
validation contract; newly selected candidates do not retroactively seed them.
An accepted collision is also a repair trigger, even if the older scheduler did
not mark that player's interval. Only the accepted winner's independent root
bracket is added, with an exclusive end and the same life/view boundaries.
`collision_target_intervals` records this expansion. Unresolved conflicts add
no intervals, and existing strong observations/tracking remain protected.
Before arbitration, a derived binding view blocks raw claims that occupy another
player's protected current observation/tracking center. The existing 0.5-unit
visual collision radius is reused. These claims cannot seed new decisions;
`protected_center_conflicts` retains their evidence. Shared regions and
interpolated positions are not exclusive owners. Preserving the older strong
output records a conflict rather than proving that its identity is correct.

## Frozen six-round development result, 2026-11-18

The final comparison retains all 568 exposed reference cells, including prior
and shared-region representatives. Each map axis ranges from 0 to 100; errors
are Euclidean distances in that coordinate space, not error percentages.

| Measure | Original baseline | Adaptive output |
|---|---:|---:|
| Scored references | 568 / 568 | 568 / 568 |
| Mean distance | 1.082394 | 0.570293 |
| P95 distance | 7.428047 | 1.413151 |
| Maximum distance | 31.731740 | 20.672944 |
| Distance at most 3 | 518 / 568 | 552 / 568 |
| Distance above 10 | 5 | 5 |
| Distance above 20 | 3 | 1 |

The two original largest errors become 12.454255 and 12.749051. Both remain
`prior_only`, using genuine same-scope visual roots 10.644 and 7.858 seconds
away. Their uncalibrated uncertainty still covers the full map. These are
better representative priors on the development references, not visually
recovered trajectories. The remaining maximum of 20.672944 is an unchanged
legacy prior. No new reference crosses the 3, 5, 10 or 20 error thresholds.

All 21,817 native frames and 218,170 ordered player records survive. Of 8,451
original evidence-free placeholders, 289 receive rooted model positions, 359
receive explicitly labeled supported priors, and 7,803 remain unresolved.
Therefore full-video coordinate completeness has not been achieved, despite
all sparse reference cells having an output. Remaining justified bounded
estimates and shared regions are preserved.

Execution ran supplementary detection and identity on 5,325 actual native
frames and made 207 actual CoTracker calls. Raw outputs, rejected candidates, model/source hashes and
prediction freezes remain local. Validation includes 226 relevant integration
tests and six actual-video browser checks with 36 native-PTS checks, playback,
ten stable UID slots and explicit unresolved-position display. Independent
generalization, continuous identity switches and fully hidden-position
accuracy remain unaccepted; this is a development result.

## Identity-collision follow-up

The follow-up keeps the same models and frozen raw inputs. Across six rounds,
867 sampled-time identity conflicts are resolved and 1,014 retain ambiguity.
There are 4,294 duplicate physical observations collapsed before arbitration.
All 867 accepted winners create audited repair brackets; the previous schedule
alone did not trigger repair at some newly resolved conflicts. An intermediate
run that exposed this integration gap is retained as diagnostic evidence. A
second diagnostic run exposed one new cross-player current-resource conflict;
the final run adds the generic protected-center guard before arbitration.
Eighteen raw claims are blocked by this guard, including source-pass duplicates.

At the inspected Zellsis frame, the final interpolation bracket shrinks from
600.600 ms to 66.733 ms and the displayed uncertainty radius from 7.4054 to
2.6006 plot-coordinate units. The output remains interpolated at the unsampled
native timestamp, with assigned identity and conditional survival. This is
neither a new direct observation at that timestamp nor a life-state correction.

All original 21,817 frames and 218,170 ordered player records remain, including
7,803 unresolved non-dead positions. Six actual-video browser checks cover
36 native timestamps, playback, overlay geometry, null positions and unchanged
life records. The relevant test set has 319 covered tests: 316 pass in the
primary environment and three solver-dependent cases pass separately in the
solver environment. Collision choices remain heuristic and experimental;
passing these checks does not establish independent continuous accuracy.

Against the preceding adaptive output on the same 568 exposed reference cells,
mean distance changes from 0.570293 to 0.553968 and P95 from 1.413151 to 1.357743.
Maximum distance remains 20.672944. Counts above 3/5/10/20 change from
16/11/5/1 to 15/10/4/1, with no new threshold crossings and no missing reference
outputs. Nineteen reference cells change: nine improve and ten regress slightly;
the largest regression is 0.495507 coordinate units. The follow-up improves
aggregate development metrics but does not eliminate the remaining extreme error.
