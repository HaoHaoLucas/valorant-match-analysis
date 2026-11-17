# Corroborated CoTracker path refinement

This experiment reuses frozen CoTracker and detector outputs, without additional
neural inference or changes to the extreme/no-anchor recovery pipeline. It
addresses a specific general limitation: an inferred overlap region can exclude
a better visual trajectory. Old inferred geometry remains an alternative, not a
hard veto against sufficiently corroborated machine evidence.

The primary `supported` variant retains eligible original CoTracker estimates.
For a group-shared position outside its original region, two qualified same-UID
detector observations must bracket that timestamp and agree with the track to
within 1.5 plot units. The two distinct evidence IDs must span 100-1000 ms.
Missing tracker samples, contradictory qualified detections, invalid views,
round/life/conditional-state transitions, gaps over 300 ms and window boundaries
break corroboration. There is no extrapolation beyond the validating anchors.
Model agreement is not independent identity proof. Existing CoTracker proposals
already use two raw-time seeds; no new forward/backward inference is claimed.

Positions are copied from the tracker. Sources, identities, overlap membership,
life state, human-confirmed positions, assigned observations, priors and nulls
are preserved. An overridden group region gains a separate uncalibrated square
hypothesis envelope with half-width 1.5 plot units. The original polygons remain
intact; no convex hull connects disjoint alternatives. Consumers must apply the
patch's uncertainty as well as its coordinate. The representative position does
not mean the overlapping identities are resolved.

Four outputs freeze before scoring: `region-locked` retains the earlier hard
geometry gate, `supported` permits corroborated region overrides,
`supported-joined` additionally rejects an entire correction run if an entry or
exit adds over 0.5 plot units to the original step, and `bracketed-only` requires
corroboration for every replacement. The join guard is deliberately a separate
ablation: an inaccurate baseline can itself make a necessary correction look
discontinuous. It does not blend estimates into synthetic coordinates.

All thresholds are predeclared development heuristics in the 0-100 plot coordinate
system, not pixel-invariant or calibrated physical tolerances. The experiment
accepts no reference labels. Inputs, both source modules, policy and outputs are
hashed; a new output directory is required. Run
`python -m src.vod_enrichment.trajectory_cotracker_refinement --help` for the CLI.

Acceptance uses the same frozen twelve windows and 568 exposed references, with
102 references inside windows. Report paired errors, all-slot coverage, region
overrides, motion/joins and representative failures. These reused development
references cannot establish blind generalization or continuous identity accuracy.
Production defaults remain unchanged pending validation.

## Frozen development result

The 2026-11-18 run retained every reference and all 218,170 native player slots.
Of 1,124 tracker candidates outside inferred group regions, 957 obtained visual
corroboration. The primary candidate changes 16,002 coordinates. All 25,341
prior-only and 27,710 null positions, assigned observations and human anchors
remain fixed. Materialized candidate files were checked field by field against
the baseline and sparse patches, including the uncertainty additions.

| Variant | All 568 mean error | Window 102 mean error | Within three, all refs |
| --- | ---: | ---: | ---: |
| Baseline | 1.082394 | 1.067970 | 518 |
| Region-locked | 1.076814 | 1.036898 | 518 |
| Supported | 0.980619 | 0.501228 | 525 |
| Supported-joined | 0.991783 | 0.563393 | 524 |
| Bracketed-only | 0.980745 | 0.501927 | 525 |

The primary candidate improves 63 reference positions and worsens 24. Overall
P95 changes from 7.428047 to 7.029903; maximum error stays 31.731740. Window
references within three increase from 92/102 to 99/102. The earlier broader
CoTracker experiment scored about 0.9784, so this result does not outperform that
experiment: it recovers most of its gain under stricter state/anchor safeguards.

Strict native-dt, valid life/conditional-state window segments show a 43.2%
decrease in the time-weighted acceleration proxy. This is a roughness diagnostic,
not physical accuracy. The largest introduced window-boundary step remains
0.508524 plot units. Rejecting complete runs reduces that to 0.306360 but worsens
mean position error; it is not selected as the primary variant. Bracketed-only
introduces no new window-boundary step in this run and remains a conservative
alternative with nearly identical sampled error.

Forty tests pass across both selectors. Six native-frame cases, including the two
largest regressions, passed browser loading/layout checks. The largest sampled
regression is 0.254304 to 0.514520. These are frozen, reused development windows;
full-clip generalization and continuous identity correctness remain unvalidated.
