# Structured HUD information module

## Assisted source review supersedes blind UI (2026-11-08)

The user explicitly rejected blind labeling and requested prediction prefill for
all prepared packets. `recognition_source_splits.json` now records a scoped HUD
resource review override for the calibration/test sources; source splits and
gradient-training restrictions remain intact. The general recognition blind
reservation flags are preserved for other tasks.

`hud_resource_assisted predict`, `refine` and `upgrade` read the acquired frames,
apply the armor glyph and guarded zero-ring candidates, and update the existing
packet URLs in place. Original pages/manifests are backed up. Draft keys remain
unchanged; browser migration merges human labels and nonempty edits onto fresh
candidate fields and separately backs up the old browser draft. Restoring an old
export likewise preserves human annotations with the new exposure metadata.
The mandatory per-card round/layout form is removed. Death/unsupported cards
are left blank for manual skipping. No candidate is automatically a human label.

The existing import command in `hud_resource_blind` also accepts these explicitly
authorized assisted manifests. It preserves `prediction_seen: true` and
`annotation_mode: assisted`; absent verified round context yields no independent
event-block count. It does not score or train. New reports describe source-held-out
assisted human review, not a blind acceptance result. The blind workflow below
is historical and no longer the requested workflow for these resource packets.

## Blind source preparation (2026-11-08)

`hud_blind_sources` samples real native 1080p PTS from anonymously accessible
video using bounded HTTP ranges. Its source allocation and timestamp sampling
plan are saved before acquisition. Third-party times are hints only; no RIB or
candidate predictions choose frames. Existing LOUD–NRG calibration and
LEVIATAN–G2 test allocations remain locked. The first material uses Abyss and
Summit as additional maps relative to the resource development clips.

`hud_resource_blind prepare --frames <frames.json> --output <new-root>` uses
the existing resource review template with empty inputs and at most 30 native
cards per packet. Each packet has a distinct draft key. Reviewers confirm the
actual round from the full frame and the intact active layout before submitting.
Round confirmations propagate only to cards from the same source PTS. Death,
buy and transition cards are skipped in this active-only first packet series.
This does not establish acceptance for purchase-phase resources.

`hud_resource_blind import-reviews --batch <packet> --reviewed <export>
--output <new-import>` verifies the exact locked allocation, immutable context,
frame/crop digests, field types and explicit human context confirmation. It
preserves `prediction_seen: false` and saves references without scoring any
reader. Do not route these packets through the development review importer.
Test inference/scoring remains blocked until calibration and final candidate
freeze. The pre-calibration snapshot is not a final test release. Agent strata,
readable quotas and ready/not-ready quotas still require verification; collected
card counts alone do not establish sufficiency.

## Armor glyph candidate (2026-11-08)

`FullReader(..., armor_glyphs=True)` enables the separate native armor candidate.
It segments one or two bright glyphs inside the shield, normalizes their size,
and ranks the existing pinned health digit templates. This avoids dropping the
tens digit when whole-region armor matching only finds the units digit. It does
not add templates derived from the new human references or train a model.
The candidate is restricted to the pinned active layout and visible cards;
buy/death/unsupported crops and blank regions retain the original result.
Blank-to-zero continues to use the separate human-confirmed display policy.
Scores are uncalibrated development rankings, not acceptance confidence.

`hud_resource_refine --source <frozen-run> --model <existing-zero-model>
--reference <field-references> --output <new-run> --armor-glyphs` replays frozen
raw readings, saves new predictions before scoring, and compares all human
fields. It also verifies that life, HP, credits and skill fields remain unchanged.
The new 28-card development feedback improves armor 20/26 to 26/26, point output
22/25 to 25/25, and ready output 25/28 to 28/28, with all emitted values correct
on those references. Zero-ring refinement reuses the existing opt-in model;
unreviewed changed predictions are not automatically reference labels.
This optimization does not promote either candidate to the normal runtime.

## Resource execution update (2026-11-08)

`hud_resource_run --all-development` selects existing 5 fps development windows,
validates their locked source allocation and frame hashes, and deduplicates exact
asset/PTS overlaps across clips. `--frames-per-clip 1` is a bounded annotation
scout: it reads the first actual frame of each window and explicitly disables
continuous temporal evaluation in its report. It does not replace the existing
5 fps complete-window results. FullReader and life policy remain unchanged.
Raw output receipts and copies of producer code, layout and display/semantic
configuration accompany new runs. Availability is also split by observed agent,
phase and screen side. The adapter now retains the observed agent for downstream
reports; this is a candidate identity, not an independent agent label.

`hud_resource_review prepare --run-dir <run> --output <new-packet>
--exclude-reference <prior-field-references>` skips already reviewed source,
round and slot groups. Selection balances candidate numeric/state patterns,
unknowns, agents, phase and side instead of favoring cards with the most outputs.
One card per source/round/slot and the 30-card cap remain enforced. Candidate
feature counts in `selection-report.json` are sampling hints, never human labels.

`python -m src.vod_enrichment.hud_resource_audit --run-dir <run>
[--reference <field-references>]` writes `RESOURCE_AUDIT.md` and
`resource-audit.json`. It enumerates all fields even when no labels exist,
records observed rounds separately from verified semantic mappings, lists
unmatched reference cards and retains field confidence intervals/strata.
Scouting and prediction-exposed reference evaluation cannot promote a default.
Unknown match versions cannot activate even an accidentally verified profile;
invalid verified charge metadata stays unknown rather than crashing or emitting
a semantic zero. The preview exposes semantic configuration provenance.

Existing 19-card development feedback is insufficient for the requested gates:
there are no ready-positive references, no blind field references and no verified
historical-patch skill mappings. Calibration/test sources have layout samples
on disk but lack blind field labels; they must not enter this development queue.
Further resource models, default promotion and temporal integration depend on
the corresponding field labels and acceptance, not engineering test results.

The active milestone is complete HUD resource reading for the current 1080p
layout. Life policies and model baselines remain frozen. Armor, economy, skill
and ultimate readings remain candidates until field-specific visual acceptance.

## Human-confirmed blank armor semantics

On 2026-11-07 the reviewer explicitly confirmed that an empty armor display means
zero armor in this layout. `hud_resource_display_policy.json` pins this convention
to the active-layout digest and preserves the human source statement. The reader
may output semantic zero only when the native armor ROI is blank and the existing
card-visibility evidence is valid. It preserves numeric reads; failed OCR with
bright glyphs, unsupported layouts, buy-phase crops and inactive/death cards do
not automatically become zero. Evidence records `blank_no_numeric_glyph` and the
display-policy version; it does not claim a printed digit zero was seen.

The original export/import remains unchanged. `hud-resource-import-002` derives
corrected resource references from import-001, interpreting its ten not-displayed
armor entries as zero under the new human confirmation. This supersedes only
armor absence semantics. The simple review page offers a one-click no-armor (0)
button. This explicit user clarification supersedes the earlier blank-armor
limitation recorded in development reports.

The resource-model pilot trains a separate frozen ResNet-18 encoder/linear head
on ten round-1 ring ROIs, masking the agent icon; nine round-2 ROIs are held out.
The standalone zero/positive model gets only 3/9 held-round states correct. The
opt-in combined candidate preserves existing positive/full-ring reads and only
uses the model on explicit empty-ring ambiguities. Its point outputs improve
from 7/9 to 9/9 on the held round, and from 9/19 to 19/19 across both rounds.
These are development feedback, not independent acceptance. Ready-positive and
unreadable classes and independent calibration are missing; the model remains
opt-in. No life model or threshold was retrained.

## Resource development run (2026-11-07)

`python -m src.vod_enrichment.hud_resource_run --root <recognition-root> --output
<new-directory>` re-reads three fixed 5 fps development windows through FullReader
and HudInformation. It preserves old outputs, validates pinned frame bytes and
source allocation, saves raw readings, native crops, ten-slot observations,
per-field availability and unknown reasons, and renders `review.html`.
Availability counts all slot observations; it is not human-readable coverage or
accuracy. The page shows the source frame, ten slots, field ROIs, and unknown or
conflict filters. Error findings require explicit human labels.

Names retain the existing stable sampling/cache. Credits OCR runs on every
sampled frame and may reuse only identical native ROI pixels, shape, side and
phase. Buy-phase ability candidates now retain the underlying detector dump,
including explicit zero observations. Zero marks remain physical observations;
they do not establish semantic exhaustion without a verified mapping.

`hud_resource_profiles.json` inventories Omen, Sova, Cypher, Fade, Neon, Phoenix,
Skye, Viper and Chamber across both phases and sides. Entries are deliberately
unverified: the local layout itself is a candidate, the actual match patch and
physical-slot semantics have not been independently verified. A profile must
match the exact layout digest, game version, agent, phase and side; each semantic
mapping/cost needs `verified: true` and nonempty sources. Never copy current
live-game costs into an unknown historical match patch. Config inventory does
not mean all nine agents are supported or visually accepted.

`python -m src.vod_enrichment.hud_resource_review prepare --run-dir <run>
--output <new-packet> [--limit 30]` prepares at most 30 multi-field native cards.
It takes at most one observation per source/round/slot; candidate values remain
separate from initially empty human labels. Drafts persist locally and can be
exported/restored. Run `import-reviews --batch <packet> --reviewed <export>
--output <new-import>` to validate evidence, allocation, protected metadata,
explicit field confirmation and human provenance. It writes the existing
`hud-field-reference-1` schema and field error feedback. These prediction-exposed
cards are development evidence only. Existing pending life reviews are untouched.

The resource review page uses Chinese labels, ordinary numeric inputs, 0–3 mark
shortcuts and ready/not-ready buttons. Candidates are prefilled but remain
unverified until the reviewer confirms the card (Enter). Blank fields stay
unknown; unreadable, not displayed and skip are separate actions. Semantic skill
IDs are not requested from the reviewer. Optional display-state/ultimate-total
inputs are collapsed. Drafts, undo, export and restore are available; reviewer
identity defaults to a local human reviewer and can be changed under More.
`hud_resource_review refresh --batch <packet>` updates an existing packet's view,
backs up the previous HTML and preserves the manifest, evidence and browser draft
storage key. Existing field applicability is retained when confirming unchanged
labels imported from the older view.

`evaluate_resources` reports exact accuracy when output, readable coverage,
correct/readable, Wilson 95% intervals, unreadable output rate, ready precision
and recall, and agent/layout/side strata. Repeated adjacent frames do not add
independent source/round/slot reference points. A development threshold requires
100 such readable points per field, plus 30 ready and 30 not-ready points for
ultimate readiness; independent acceptance still requires separately frozen blind
references and thresholds. Missing labels produce no accuracy claim. Per-agent
two-round semantic verification remains an external acceptance prerequisite.

`ResourceStability` is an opt-in utility restricted to explicitly accepted fields;
it is not enabled in the reader. Two equal adjacent valid samples confirm a
value; unknowns, context changes, cuts and sampling gaps reset the chain. Events
are resource changes with observation/confirmation times, never inferred casts.
`merge_assisted` is a separate product-layer helper retaining visual and assisted
values, provenance, conflicts and explicit selection; the video adapter never
loads replay truth.

Remaining prerequisites: verify match patch and semantic mappings, label resource
cards, acquire blind calibration/test references, compare task-specific native-ROI
models where the measured reader fails, and accept fields separately before
enabling stability/defaults. No new resource model is trained on life labels.

`hud_information.HudInformation` wraps the existing video-only `FullReader` without
changing its legacy output or production defaults. It can also adapt frozen raw
readings through `observe(frame, reading)` for reproducible development diagnostics.
The adapter never opens RIB or human references. A caller supplies the independently
established map roster, source asset, round and layout configuration.

```python
base = FullReader(dependency, layout, agents=[], ocr=True)
hud = HudInformation(layout, roster, evidence_dir, reader=base,
                     asset_id=asset_id, round_uid=round_uid)
observation = hud.read(native_bgr_frame, source_pts_ms)
```

The schema is `hud-information-1`. Each frame has layout, asset, round and ten slot
records. Each field has `value`, `status`, `unknown_reason`, `player_uid`, source
PTS, slot, native crop reference, method/version, model version, raw score, visual
observation and separate temporal result. Candidate presence is not independent
validation. Unknown identity does not suppress numeric ROI observations.

| Output | Current meaning | Evaluation status |
| --- | --- | --- |
| `identity` | Stable exact-name/agent interval, with optional repeated-name candidate | Development endpoints only |
| `life` | Explicit configured short-window policy, separate from visual inputs | No continuous all-slot reference |
| `card_state` | Dedicated card-classifier candidate | Classifier not available yet |
| `health` | Numeric template candidate, range checked, no history fill | Numeric human labels missing |
| `health_readability` | Numeric reader succeeded; otherwise unknown | No visual unreadability classifier |
| `health_bar` | Existing combined geometry/glyph candidate | Not calibrated |
| `health_bar_geometry` | Geometry-only observation without requiring numeric glyphs | Not sufficient alone to prove life |
| `armor`, `credits` | Independent numeric candidates, applicable-layout checks | Not validated |
| `ability_N_visible_marks` | Physical display-slot mark count, with original detector evidence | Candidate only |
| `ability_N_resource` | Agent/layout/version-specific semantic resource | Unknown until slot semantics verified |
| `ability_N_icon/display_state/numeric_value` | Interfaces and native crops retained | Readers not implemented |
| `ultimate_points/required/ready` | Separate observations and semantic denominator | Required cost unverified; full ring never implies hardcoded points |
| `resource_change_events` | Future resource-event interpreter | Not implemented |

## Native evidence and derived inputs

`NativeEvidence` saves lossless PNGs keyed by pixels, retaining full-frame box,
source PTS, source asset and byte hash. Source cards, names, portraits, HP, armor,
economy, skill slots, ultimate and health bars are unmirrored native pixels.
Right-side source coordinates and the legacy physical ability-slot swap are
explicit; neither is an agent-specific ability mapping. The legacy reader's own
preprocessing remains identified by its pinned source version.

An optional `death_model_input` masks the name ROI and letterboxes the card into
a derived classifier input. It never modifies native card/name evidence. Later
field labels can point at existing crops without downloading, decoding or locating
the card again. Inputs whose layout is not established remain unknown.

## Evidence independence

Missing numeric HP is unknown, not zero or death. A calibrated alive card can
support life with missing HP; a high uncalibrated dead-card score cannot override
positive HP/bar evidence. Candidate contradictions have their own output.
No field inherits a whole-card trust flag. HP/armor/credits are not populated from
life history, a roster, RIB or one another.

Default life policy is the conservative visual policy. `rule_candidate` is an
explicit experimental choice retaining the economic-icon proxy; it is not a
dedicated card classifier. No new runtime default or model deployment follows
from introducing this interface.

## Field references and evaluation

The existing human card/life records do **not** label exact HP. Per-field reference
records must explicitly verify each field. Optional `hud-field-reference-1` input:

```json
{
  "version": "hud-field-reference-1",
  "references": [{
    "sample_id": "source-review-unit-id",
    "asset_id": "source-asset-id",
    "video_ms": 1234.5,
    "slot_index": 0,
    "labels": {
      "health": {
        "readable": true,
        "value": 10,
        "crop_sha256": "native-health-crop-file-sha256",
        "verified": true,
        "reviewer_type": "human",
        "reviewer": "reviewer-id",
        "label_source": "human_video"
      }
    }
  }]
}
```

Unreadable numeric references have `value: null`. Unverified suggestions never
enter a score denominator. Scoring uses exact source PTS and checks supplied crop
digests. Numeric coverage, conditional exact accuracy and exact-correct over all
readable references are separate. No HP reference means no numeric accuracy.
Whole-clip death precision/recall still require continuous state references.

Development runner:

```text
.venv-vod/Scripts/python.exe -m src.vod_enrichment.hud_information_run
  --root <recognition-root> --output <new-directory>
  [--clips <clip-id> ...] [--field-reference <human-field-sidecar>]
```

It adapts frozen video-only raw observations and persists the new structured
results before loading human references. The initial default selection is three
existing windows covering low HP, a death transition and death cold start. This
does not expand the annotation queue or claim new model accuracy.

## Numeric HP review preparation

`python -m src.vod_enrichment.hud_health_review prepare --root <root> --output
<new-packet>` selects at most 30 targeted field examples from frozen 5fps
observations. All current packet inputs are training/development. It deduplicates
source keys, pixel crops and same-event/slot/value neighbors, limits repeat event
blocks, balances screen sides and caps repeated full-health examples. Raw source
frames and native health/card/context crops are retained without video decoding.

The review page changes only HP field labels, with candidate values and quick
absence/unreadable/uncertain actions. Export format is hud-health-review-1.
`import-reviews --batch <packet> --reviewed <export> --output <new-dir>` validates
inventory, split, exposure, file hashes and numeric labels; it writes
hud-field-reference-1 references and assisted-development feedback.

Label `value` means displayed digits. `validity` is separately one of applicable,
stale_or_transition, not_displayed or uncertain. A visible stale 10 can train
digit transcription but must not be evidence of alive/current 10 HP. Unknown
readability is human-checked but not a verified numeric label. It is retained
in the import and excluded from numeric scoring. Current-HP scoring filters
applicability separately. Do not use this prediction-exposed packet as a blind
calibration or independent-test sample.

## Experimental proxy-gap handling

GapTolerantLifeTracker in hud_life_gap.py is a separate opt-in development
candidate; it does not change HudInformation or production defaults. At most
150ms missing proxy evidence can retain an internal chain. Missing frames
remain unknown and add no positive observed support duration. Cold-start
threshold remains 1s; ordinary support remains 400ms / at least three points.
Use hud_life_gap_experiment for the frozen full-window comparison and
hud_context_replay to distinguish cold reset from continuous 5fps/15fps input.
Current development evidence is life-gap-002 and life-context-002. The newly
imported HP references are consulted only after predictions are serialized.
