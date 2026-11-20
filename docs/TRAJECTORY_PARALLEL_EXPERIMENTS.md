# Parallel trajectory experiments

The 2026-11-18 experiment compares final representative coordinates, including
shared-region points and priors, on the same 568 exposed development references.
Each axis uses 0-100 registered map coordinates; error is Euclidean distance in
that space, not a classification error rate. All candidates retain the 21,817
native frames, 218,170 player slots and 190,460 non-null baseline positions.

| Candidate | Mean | Median | P95 | Distance at most 3 |
|---|---:|---:|---:|---:|
| Current resolved-overlap baseline | 1.082394 | 0.259646 | 7.428047 | 518/568 |
| Region-constrained temporal path selection | 1.079126 | 0.259646 | 7.428047 | 518/568 |
| Additional native-frame detection and identity | 0.984032 | 0.248218 | 7.029903 | 525/568 |
| CoTracker3 offline window tracking | 0.978368 | 0.247215 | 7.029903 | 525/568 |
| Undo circle-anchor representative shifts | 1.407453 | 0.287190 | 7.686519 | 489/568 |

The visual arms run on the same twelve four-second windows, selected from
baseline source uncertainty without reference coordinates. Their 102 shared
window references have mean 1.067970 before either experiment, 0.520233 with
additional detection and 0.488690 with CoTracker. Outside these 48 seconds,
the baseline is retained. The full-reference improvements therefore do not
describe a full-round dense or CoTracker rerun. The difference between the two
visual arms is small and is not evidence of general model superiority.

## Executed candidates

- `trajectory_joint_path` selects a sequence of existing region-constrained
  candidates between fixed identity-grounded alive endpoints. It changes 2,652
  inferred cells across six rounds, including seven reference cells. It does
  not jointly reassign identities or optimize all players together. The
  zero-temporal ablation exactly reproduces the baseline. A large unsampled
  displacement switches between existing disconnected prior regions; visual
  context supports investigating it, but provides no independent truth.
- `trajectory_visual_trials --arm dense` reuses the pinned circle detector,
  agent checkpoint and learned color model. It decodes 2,880 native frames,
  skips eight invalid frames and executes 2,872 frame pipelines, producing
  17,267 coordinate proposals. Of 90 changed reference cells, 64 improve and
  26 worsen. The largest worsening is 0.365413 map-coordinate units.
- `trajectory_visual_trials --arm cotracker` uses official CoTracker3 offline
  weights and original raw direct identity seeds, independently of the dense
  arm. Sixty-frame chunks with sixteen-frame overlap bound GPU memory. Two
  temporally distinct seeds must agree and be visible; continuous frame and
  life-segment validity guards prevent crossing cuts, death or revival. The
  run makes 59 tracker API calls and produces 17,915 proposals. Of 91 changed
  reference cells, 65 improve and 26 worsen; maximum worsening is 0.260217.
- The anchor ablation restores recorded pre-refinement coordinates while
  retaining current membership decisions. It is a coordinate-only diagnostic,
  not a publishable sidecar with restored uncertainty. Its degradation argues
  against removing the existing circle-anchor refinement wholesale.

Visual proposals are separately normalized into strict, source-preserving
comparison patches. This deliberately retains the baseline source category for
paired stratification; proposal provenance distinguishes new detector evidence
from point-tracker estimates. Such categories must not be interpreted as a
published evidence upgrade. Raw output bytes and proposed coordinates are
preserved, with separate derivation receipts. Dense inference began before its
loaded source hash was captured; this limitation is recorded rather than
represented as a complete launch receipt.

## Validation and disposition

Thirty-nine experiment tests cover fixed denominators, exact ordered PTS/UID
matching, invalid-view/death/revival barriers, candidate-region constraints,
coordinate transformations and independent-query consensus. The shared audit
rejects unmatched patches, false observed/tracked promotion and nonfinite
positions. Missing coordinates cannot improve the fixed-denominator metric.
Candidate outputs freeze before evaluation; the visual worker receives no
metric feedback until both visual arms have frozen. Existing references remain
exposed development material, not a blind or independent benchmark.

Source-frame galleries include improvements and regressions, exact decoded PTS
and baseline fallback labels. Generated evidence, images and downloaded model
weights remain local. No default policy changes. Further work should extend
the two visual candidates to complete rounds and independently reviewed sources,
then evaluate any fusion separately. Continuous identity switches and fully
hidden-player accuracy remain unassessed without appropriate gold.
