# Agent/team and structured HUD: development diagnostics

## Current integration index (2026-11-09)

The actual local `CURRENT.json` now names four authoritative corrected imports:
`import-003`, `import-004`, `import-005`, `import-007` for review-001 through
review-004 (28/18/30/30 review units respectively). The unified crop ledger is
`inventory-005`; crop counts and review-unit counts are different denominators.
The earlier three-batch inventory below is historical.

v1 remains the card-life comparison baseline; `hud-life-v2-001` is a candidate
study, not a replacement or independent acceptance. The latest offline study is
`multisource-001/offline-001/report.json`, which preserves original observations
and subsequent confirmation times. Current-layout resource feedback comprises
19 confirmed cards / 152 fields (`hud-resource-import-002`); armor and ultimate
ring candidates remain field-specific development evidence. The skipped death
card is not a zero or life label. Later weapon/resource work is indexed separately
in `HUD_INFORMATION_MODULE.md` and `HUD_WEAPON_READING.md`.

The six-full-round integration, adopted/candidate decisions and separate minimal
engineering completion flag are now described in `VOD_TRAJECTORY_STAGE1.md`.
All 100 frozen frame references are exposed development diagnostics, including
historical blind groups. Independent accuracy acceptance remains false; full
HUD feature completion is not a prerequisite for the minimal trajectory closure.

The current human reference index is the local ignored file
`exports/vod_enrichment/trajectory/stage1/recognition/20261105/CURRENT.json`.
It points to corrected imports `import-003` (review-001, download `(3)`),
`import-004` (review-002, download `(2)`) and `import-005` (review-003, download `(4)`).
The current three batches contain 99 crops (41 avatar, 58 HUD) from 76 review
units. `inventory-002` additionally reconciles 34 historical seven-agent/error
review crops, yielding 133 unique crops including five nonplayers. Old labels
retain their original scope; no missing quality fields are invented. These
are train/development materials, not calibration or independent acceptance.

## Completed comparisons, 2026-11-05

- `localization-001`: single-class circle-center-v2 matched 29/29 real human
  avatar targets. Center error median 0.896 px, P95 2.826 px. Native detector
  boxes and human centers are in full-frame coordinates. Center-only and
  center-plus-scale crops are separate. Texture MAE describes input change,
  not classification loss. Unlabeled other detections cannot count as false positives.
- `slots-001`: fresh target-slot OCR at approximately 1 Hz, map-specific cached
  VLR roster, no RIB labels. Strict name-plus-agent binding assigns 15/16 labeled
  endpoints, all 15 names correct. Asuna's readable name lacks an agent template.
- `rule-ablation-003`: opt-in repeated exact-name binding assigns 16/16 endpoints,
  all names correct. It needs two fresh OCR readings, score >= .98, >= 400 ms,
  <= 1500 ms between readings, unique exact roster name, and no conflicting agent.
  These thresholds are provisional development settings, not calibrated guarantees.
- At six labeled death transitions, the legacy rule eventually confirms all six
  within the supplied context (delay 1.001–2.603 s after first visible death).
  The opt-in temporal proxy candidate confirms all six at 0.400–2.002 s.
  Endpoint unknowns must not be called missed events.
- In six death-cold-start clips, legacy produces no dead output; the candidate
  produces dead after 1.001–2.402 s of clip input. Sparse labels cannot establish
  the false-event rate throughout these clips or prove death precision >= 99%.

## Candidate boundaries

`SlotBindings(..., allow_exact_name_only=True)` and
`LifeTracker(policy='rule_candidate')` are opt-in development candidates.
Default runtime policies are unchanged. The latter retains the existing economic
icon death proxy, requires absent/zero HP and an explicitly absent active health
bar, and marks outputs `experimental_rule_proxy`. It is not a calibrated card
classifier. Death from cold start needs at least 1 s of temporal support;
normal changes need at least three points spanning 400 ms. Positive HP, active
bars and unresolved special windows cannot be overridden by the death proxy.
Phoenix is handled by the per-window special-state flag in this candidate.
The visual policy still rejects uncalibrated proxies.

The slot diagnostic measures one target slot per clip and exact player names.
It does not establish cross-slot assignment quality or independent team mapping.
Full short-window false events, 15 fps boundaries, agent classification, RGB vs
gray classification and calibrated dedicated card models remain outstanding.

## Reproduction

Use `.venv-vod/Scripts/python.exe` for HUD/OCR; use
`.venv-smoke/Scripts/python.exe` for the CUDA detector. Every output directory
must be new. All commands are `python -m src.vod_enrichment.<module>`:

| Module | Arguments |
| --- | --- |
| `recognition_localization` | `--root <recognition-root> --candidate <candidate-model.json> --output <new-dir>` |
| `recognition_slots` | `--root <recognition-root> --output <new-dir>` |
| `recognition_rule_ablation` | `--root <recognition-root> --output <new-dir>` |
| `recognition_next_batch` | `--map-id 270-m2 --root <recognition-root> --output <new-dir>` |

Inference serializes predictions before joining corrected labels. Reports pin
inputs and producer code; changing producer code requires a new run. Generated
predictions, evidence and review pages stay ignored by Git.

## Human review status

Imported `review-003` contains 30 units: 12 Sova, five low-health-alive episodes,
seven death transitions and six death cold starts from 270-m2. This adds a second
Sova training series to the existing 134 source after human verification. No
labels are manufactured from sampling RIB. Protected 270 R13 and already
reviewed event blocks are excluded. At the time of that packet, Chamber training video was missing:
all maps of locally available allowed series 1, 134 and 270 were checked and
contain no Chamber; 274 remains development and 272 remains protected.

Nine-agent training and the full three-class card experiment remain unready.
The small binary card pilot below is an explicitly limited development experiment.

## Assisted review workflow

Prefer assisted review for future training/development batches: run
`recognition_preannotate --batch <batch> --mode avatars --candidate <candidate>`
in the detector environment, then `--mode hud` in the HUD environment.
`--mode render` refreshes the UI without rerunning inference. Open
`review-assisted.html`; the original manifest/page and previous human records stay intact.
The UI uses a separate draft key, remembers the reviewer, resumes at the first pending
item, supports bulk avatar confirmation and Enter/next, and exposes boundary previews
and A/D/U HUD presets. Only a human confirm action sets verified.

Predictions, sampling hints and common-case quality defaults are explicitly distinguished.
These labels record prediction_seen=true and annotation_mode=assisted and are admitted
only to train/development. Calibration and independent-test reviews must remain blind.
Review suggestions never count as independent references. Current packet: all 30 units
have suggestions and all 18 HUD names/teams are prefilled. One low-HP read failure is
flagged for review near the original target PTS instead of silently jumping to a death.
Prioritize flagged, conflicting and missing examples after automated diagnostics; avoid
requesting repetitive manual fields or another batch solely to satisfy raw crop counts.

## First feedback-driven optimization

`recognition_optimize --root <recognition-root> --output <new-dir>` builds a
Sova appearance guard from the earlier train-only 134-m1 samples, freezes
third-batch predictions and then scores corrected labels. The local
optimization-001 report records 11 retained Sova suggestions, one abstention,
and zero wrong retained labels in 12 development examples. This guard supports
only Sova and uses a provisional grouped-training threshold; it is not a
calibrated nine-agent recognizer. `recognition_preannotate --mode avatars` can
load the generated bank with `--templates <sova-prototypes.json>`.

HUD boundary proposals retain the last positive-alive reading, first possible
transition and first rule-dead reading separately. The nearby-frame strip
offers explicit human corrections; unknown input frames stay unknown. In
eight current development events, candidate MAE is 50.05 ms vs 150.15 ms for
the old proposal, with two early candidates remaining. No production life
policy or independent acceptance claim follows from this comparison.
The isolated preview uses its own draft namespace to preserve completed drafts.

## Full-screen diagnostics and newly reserved sources

`recognition_inventory --root <root> --output <new-dir>` reconciles the current
three batches with preserved legacy seven-agent/error crops. inventory-002
contains 133 unique crops; the normalized current dataset remains 99 crops.
`recognition_avatar_diagnostics --inventory <ledger/samples.json> --output <new-dir>`
runs existing grayscale template and ring diagnostics, recording unsupported
classes rather than accepting a sole remaining class.

`recognition_fullscreen --root <root> --output <new-dir>` freezes full ten-slot
observations, bindings, team intervals and four life-rule variants on 34 clips
plus two native-PTS 15fps refinements. `recognition_diagnostic_report --root <root>`
builds the unified ledger, coverage gaps and read-only clip viewer. Current
results are in fullscreen-001. The producer receipt pins original code, layout
and VLR metadata. Do not mutate producer files during a run.

58 labeled endpoints: legacy named binding 52 correct/6 unknown; candidate
58 correct. Other nine slots still lack human identity references. The output
unknown slot-time fraction at 5fps is 31.4% legacy named vs 16.5% candidate named;
this is not a stable-readable-HUD error metric. Whole-clip precision, recall and
false events remain null. Economic-proxy flicker in one 15fps clip prevents
confirmation and requires further evidence handling or a dedicated card model.

New reservations are in recognition_source_splits.json: train 910 / vods 1857
(Chamber), calibration vods 1866, independent test 912 / vods 1858. Each has a
compatible native 1080p layout sample inspected manually without model inference.
Only training has a downloaded video prefix. Neither calibration nor test has
blind human labels yet. Their distinct video IDs and role assignments were
locked before acquisition. Test round-count metadata conflict is retained; no
RIB/timestamp table may act as reference. Reserved sources are not model-ready
datasets. Full-clip reference gaps must be resolved before precision/recall claims.

## HUD scope: structured information, life as one field

The HUD interface now follows docs/HUD_INFORMATION_MODULE.md. Shared layout,
identity intervals, native crops and source PTS feed independent field readers.
Priority: stable identity -> life plus numeric HP -> armor -> skill/ultimate
resources -> resource-change events. No shared multi-head model is introduced.

The initial hud-information-003 run covers three existing windows / 950 slot
observations. It preserves all native cards and configured ROIs. Only the
derived death-classifier input masks names. HP is not inferred from life or
identity; missing digits are not zero. Verified numeric HP reference labels
were absent when that run was frozen. `health-import-001` now supplies 30
assisted human field references: 25 readable numbers, 23 applicable positive
values including six low-HP cases. Independent HP accuracy remains unassessed.
Legacy card/life labels must
never be counted as numeric truth. Each field records source/crop, raw score,
method/model version, unknown reason and separate visual/temporal outputs.
Skills expose physical marks separately from semantics; no unverified skill
resources, cooldowns, cast locations or resource events are generated.

Use the existing CLI: `python -m src.vod_enrichment.hud_full information
--recognition-root <root> --output <new-dir>` (one command line). Optional
--field-reference supplies explicitly verified per-field human labels.
Production defaults and existing FullReader outputs remain unchanged.

## First dedicated card model pilot, 2026-11-06

`hud_card_pilot.py` prepares only explicitly verified card-appearance frames,
trains ResNet-18 candidates, and freezes predictions before scoring. The local
`card-pilot-001` dataset has 34 cards: 13 training, three validation and 18
development cards. Whole map/round groups stay together; m1 rounds 5/15/27
are validation and m2 is development. All come from series 270, so this is
not an independent series test. Adjacent frames and numeric HP references
do not acquire card-appearance labels.

The two classes are `alive_visible` and `dead_visible`. There are no verified
`unreadable_or_transition` training examples; the binary pilot cannot reject
that class. Native cards remain intact. Only derived 224px RGB letterboxed
inputs mask names. Local pretrained weights, seed 42, head warmup and frozen
BatchNorm statistics are recorded. Frozen-backbone and partial-finetune runs
use validation loss for checkpoint selection, never development scores.

Both candidates classify all 18 development cards correctly (five alive,
13 dead). HP/bar plus economic-proxy rules do too. The proxy alone detects
all 13 dead cards and abstains on five alive cards. These sparse endpoints
show no additional model benefit, no whole-clip precision/recall gain, and
cannot establish a 99% operating point. Both models make zero false-dead
predictions on 23 applicable positive-HP checks, including six low-HP checks;
12 checks are outside training groups. Overlapping training-group checks
remain explicitly reported as regression evidence.

`rules-freeze-001` preserves the previous gap-rule candidate and its evidence.
Default policies and runtime model selection remain unchanged. M3 has now
started a binary card pilot; the full three-class and nine-agent experiments,
calibration and M4 acceptance remain pending.

`recognition_model_review.py` creates `review-004/review-assisted.html` with
30 targeted units: six Chamber, six Omen and six Viper suggestions from the
new train series 910, plus 12 distinct unresolved HUD events. Visual assistant
suggestions are not human labels. Card state is left blank rather than inferred
from a missing numeric read. Human confirmations preserve source and event
roles; m2 development and validation event groups must not enter training.
The existing gallery, batch confirmation and A/D/U shortcuts reduce clicks.
Unknown no longer changes the independent layout-applicability field, and held
Enter cannot repeatedly confirm subsequent units. Calibration/test sources
remain untouched.

## Life-supervision expansion and fixed-clip comparison, 2026-11-07

`hud_life_expansion.py` creates exact-PTS binary life supervision, distinct from
card-appearance supervision. The local `hud-life-v2-001` experiment expands
the original 13 training cards to 27 explicit human life points (14 alive,
13 dead), including explicitly labeled boundary endpoints; no adjacent-frame
propagation occurs. The three validation points and 36 development life points
retain their existing event groups. This dataset does not change the original
human records or transform life-only endpoint labels into appearance labels.

Human-only training runs seeds 42/43/44. A separate 69-sample trial adds 11
training-only labels derived from verified applicable positive numeric HP and
31 machine-positive HP/bar labels from allocated train series 910. These are
separately typed supervision, not new human labels. Each run uses the original
ResNet-18 partial-finetune recipe and validation-only checkpoint selection.

`hud_clip_model_experiment.py --candidate name=folder` compares arbitrary
frozen candidates on the same 36 clips, 1160 frames and ten slots. It retains
the same binding, layout gate, numeric conflict guard and temporal policy.
Experimental argmax admission is explicitly uncalibrated and never enables a
production model. The 27-sample runs show no new temporal accuracy gain on
the existing sparse reference; the 69-sample trial loses one dead-at-reference
confirmation versus v1. More easy positive samples do not establish progress.
V1 remains the comparison baseline; no production promotion occurs.

Reports: local `hud-life-v2-001/report.md` and
`card-clips-v2-001/report.json`. Existing full-window false/missed-death metrics
remain unavailable without interval references. `review-005` reuses the
existing assisted UI for 22 new-source training candidates (10 death, five
lower HP, seven ordinary) and the eight previously fixed interval windows.
It adds no UI features or automatic human labels. New training labels and
interval notes require actual human confirmation before further training or
whole-window scoring. Calibration/test sources remain untouched.
