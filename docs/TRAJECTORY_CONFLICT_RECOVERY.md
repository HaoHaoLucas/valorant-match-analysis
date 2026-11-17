# Short-gap recovery after overlap constraint conflicts

An overlap constraint can reject a shared position while leaving that original
position in the display reconstruction. Alternating between that fallback,
constrained shared positions and direct observations creates abrupt jumps.

`src.vod_enrichment.trajectory_conflict_recovery` repairs the complete unsupported
interval between two fixed observations when it contains an unresolved overlap
constraint conflict. It runs after overlap constraints and visual refinement,
before final display export. This is an explicit export stage; callers must invoke
it to obtain repaired output.

```sh
python -m src.vod_enrichment.trajectory_conflict_recovery \
  --input-root LOCAL_RECONSTRUCTION_CANDIDATES \
  --output NEW_LOCAL_RECOVERY_DIRECTORY
```

The input tree contains `display-reconstruction.json` files. Output is a separate
candidate tree with per-round audits, input hashes and an output receipt. Existing
outputs are never overwritten. Reference labels and RIB replay are not inputs.

## Eligibility

- Both endpoints are observed, assigned to the same player, and have distinct
  observation evidence. Evidence shared with another player at an endpoint blocks
  interpolation.
- The interval is at most two seconds, or the existing configured interpolation
  horizon if shorter. Native frame steps cannot exceed 300 ms.
- Round, player, life segment, life state and conditional-alive state are unchanged.
  View, layout and registration must explicitly remain valid, with no cuts.
- Every interior state is unsupported `group_shared`, with the same nonempty
  group identifier and compatible identity candidates. Human-confirmed states and
  supported visual refinements are protected.
- Endpoint displacement must satisfy the reconstruction's configured speed bound.

Accepted intervals use linear interpolation at native video timestamps, including
nonconflicting shared states inside the interval. Replacing only individual
conflict frames would preserve oscillation against their shared neighbors.
Endpoints remain fixed. Positions become `interpolated`; life, identity ambiguity,
candidate members and group identifiers remain unchanged. Provenance retains the
replaced position, source, uncertainty and conflict status. Uncertainty uses
uncalibrated endpoint reachability boxes.

## Validation snapshot

Six frozen development rounds: 514 intervals repaired, 4,590 explicit conflict
cells replaced, 6,614 total interpolated player-frame cells. Of 5,835 eligible
input conflict cells, 1,245 remain outside accepted intervals.

| Evaluation | Before | After |
| --- | ---: | ---: |
| Existing exposed manual references (568): mean error | 0.9806 | 0.7237 |
| Same references: P95 | 7.0299 | 2.3208 |
| Same references: error within 3 plot units | 525/568 | 543/568 |
| Full Split round 13 RIB comparison: mean discrepancy | 1.5821 | 1.1870 |
| Same RIB comparison: P95 | 7.7653 | 4.9371 |
| Same RIB comparison: within 3 plot units | 494/561 | 525/561 |

All 24 changed manual reference cells improved; 544 were unchanged. Manual
references were already exposed development data, not an independent test.
RIB comparison has 560 scored positions out of 561 alive references, coarse time
alignment uncertainty of ±1.5 seconds and candidate spatial registration. It
measures agreement, not verified frame-level accuracy. Coordinates use a 0–100
map plotting scale. The maximum RIB discrepancy remains 32.697 in an unchanged
prior-only case.

The motivating adjacent-frame jump falls from 4.825 to approximately 0.043 plot
units. This does not imply all jumps are repaired: long gaps, missing endpoints,
protected evidence and conflicting scopes remain unchanged. No map walkability,
teleport recognition, calibrated confidence or identity resolution is added.
