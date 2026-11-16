# Stage 1 CLI orchestration

## Minimal closure integration (2026-11-09)

The current closure configuration is
`exports/vod_enrichment/trajectory/stage1/configs/six-rounds-closure-final-20261109.json`.
It fixes the existing two maps, R2/R13/R17, nine-agent layout and 5 fps.
This run performs fresh inference because the HUD binding and life reader changed;
old raw caches are not relabeled or admitted by weakened checks.

The baseline detector and training-only agent templates remain selected. Video
slot binding now uses the existing opt-in repeated exact-name fallback, with
layout/conflict resets. The v1 partial card model is an **uncalibrated experiment**;
its offline same-candidate confirmations feed this development state stream.
Each slot retains `legacy_online`, `v1_visual`, `v1_online`, `v1_offline` and the
source/confirmation timestamps. v2, ultimate and new weapon candidates are not
adopted. Existing resource/weapon fields remain per-frame raw HUD sidecar fields;
they never become identity constraints or death confirmation inputs. Numeric credits
are sampled every 10 seconds in this configuration; skipped frames explicitly
remain not_sampled_at_this_pts, with no stale resource values carried forward.

`stage1_complete` retains its conservative false value. A separate
`minimal_end_to_end_complete` is set only by `stage1_acceptance`, after reading
this run's frozen outputs, exact-PTS evaluation, sampling audit, test XML and
browser receipt. `independent_accuracy_accepted` remains false. Historical
`blind` group names are exposed development diagnostics. Missing continuous
references remain unassessed; resurrection contracts do not prove real-video
resurrection accuracy. No further HUD feature completion is a closure gate.

Reproduce in `.venv-smoke/Scripts/python.exe`, using the existing HUD subprocess:
The measured closure run uses CPU with `OMP_NUM_THREADS=4` and
`MKL_NUM_THREADS=4`; the device is part of the immutable run identity. Interrupted
GPU attempts under contention are separate processing overhead, not evidence.
Run the browser command with the system Python (which has Playwright), or the
existing `.venv-vod` environment; `.venv-smoke` has no Playwright dependency.

```text
python -m src.vod_enrichment.trajectory_stage1 run --preflight exports/vod_enrichment/trajectory/stage1/preflight-20261104/final-prepare.json --config exports/vod_enrichment/trajectory/stage1/configs/six-rounds-closure-final-20261109.json --mode both --device cpu --output exports/vod_enrichment/trajectory/stage1/closure-20261109
python -m src.vod_enrichment.trajectory_stage1 evaluate --run <run>
python -m src.vod_enrichment.stage1_delivery_report --run <run>
python web/tests/verify_stage1_closure.py --run <run>
python -m src.vod_enrichment.stage1_acceptance --run <run> --tests <pytest-junit.xml> --browser <run>/browser-check.json --baseline exports/vod_enrichment/trajectory/stage1/runs/b958402c88c95d41c62e56679bee6f101bfa35b5ab0aa178723f80e776f07b5f
```

The report derives frame, round, review and test counts from artifacts. Current
and historical processing costs are separate. The original replay page and
trajectory-2 protocol remain the delivery interface. All batches, model weights,
screenshots and receipts stay local and ignored; back up human records separately.

### Accepted minimal engineering bundle (2026-11-09)

Run: `30d250082dff682081fc75432e6e1f626675af3af37ba394549b4f62047b4199` under `exports/vod_enrichment/trajectory/stage1/closure-20261109/runs/`.
All eight engineering gates passed: 12 paired bundles, 100 exact-PTS
reference frames, 20 challenge windows, 138 passing tests,
and 12 browser selections / 211 challenge/error jumps. Sampling checks found no
silent missing states or decode gaps. Source isolation is the documented Python
file audit; it is not an OS/native-library sandbox. The first-frame display
rounding defect was fixed and all browser checks repeated with ten-player state
assertions. `minimal_end_to_end_complete=true`; `stage1_complete=false` and
`independent_accuracy_accepted=false` remain unchanged.

The same exposed development reference set gives video-only identity coverage
38.56%; known-reference life unknown fraction changed from 46.58% to 34.71%.
This is development evidence, not independent accuracy acceptance. Resurrection
is covered by contracts; no verified real-video resurrection reference is claimed.
Read `quality.md`, `acceptance.json`, `delivery.json` and `review.html` in the run.
`source-snapshot-accepted.zip` preserves integration source and configuration;
large external media/weights/references remain hash-pinned. Stage 2 priorities
and their observed losses are in acceptance.json.stage2_impact.

## Current experiment (2026-11-04, supersedes historical audit restrictions)

The user authorized detector fine-tuning and independent ResNet-18 training,
with 270 as training source, 274 as development source, and 270 R13 excluded
from training and tuning. Historical R13 exposure remains disclosed; the new
restriction cannot restore a historically blind holdout. Frozen Stage 0
reference 92ece3f097e6cde865e7bec7256dd6acbd32d057bff7564d8a12a4ef69f14b2b
is unchanged. Backup verification checked the actual contents of 208 files.

Two human crop-review submissions contained 36 decisions. Training retained
29 clear agent crops and five confirmed non_player crops; the other two are
an upstream localization error and an unreadable real player. Suggested labels,
unmatched detector predictions and unreadable real players are never negatives.
Original submissions are backed up separately in the ignored import folders.

The detector candidate trained from circle-center-v2 for 30 epochs using the
original 27 fully labeled 270 R2/R17 images and the five confirmed negatives.
At the baseline working point, 274 recall fell from 96.06% to 95.34%, FP/frame
rose from 0.22 to 0.28, and center P95 improved from 3.52px to 3.25px. It did
not pass all replacement gates. PR diagnostics cover only stored confidence
thresholds >=0.25; they do not establish lower-confidence behavior.

The independent ResNet-18 candidate used ImageNet V1 initialization, a fixed
backbone and trained head for ten epochs, seed 42, grayscale internal texture
and a masked outer ring. At the shared empirical 0% error budget, development
agent coverage was 6.81%, versus 45.88% for training-only templates. The
non_player argmax also rejected four matched real players, so rejection stays
disabled. These are development diagnostics, not held-out guarantees. Sova and
Chamber have no training templates; unseen agents must remain unknown unless
independent compatible templates are available.

The new six-round run uses the baseline detector and fixed training-only
templates (similarity >=0.6). Named HUD colours and roster uniqueness bind
agent candidates to stable player IDs; mixed or conflicting colours abstain.
Normalized internal texture also gates short-track continuity alongside
mutually unique pixel neighbors. There is no position filling. Exact-PTS
diagnostics independently recheck agent scores and team constraints.

Independent inference runs under a Python open/Path file-access guard blocking
the RIB replay tree, frozen reference directory and Stage 0 reviews. This is
an audited Python access restriction, not an OS/native-library sandbox. Both
product modes share video observations, with RIB applied only by the assisted
adapter afterward. Training templates are allowed inference inputs and are
pinned separately from evaluation references.

The trajectory_stage1 entry point now includes baseline, detector-curves,
train-detector, prepare-identity-review, prepare-error-review,
import-identity-reviews, train-identity and evaluate-identity, in addition to
prepare/run/evaluate/report/check. `--help` on each command lists required paths.
All experiment batches, model weights, runtime configurations and reports remain
ignored; source implementation and tests remain reviewable without raw-data edits.

Current runtime configuration:
exports/vod_enrichment/trajectory/stage1/configs/six-rounds-independent-agents-20261104.json.
Execution, current contracts, exact-PTS evaluation and browser acceptance must
all complete before declaring this new engineering delivery complete. Old
twelve-result runs do not validate this new independent-agent integration.

### Completed six-round engineering run

Raw video producer: 264db6b07cdb7e55ec2d15964630344e849cff2982a475bb327310c7be402a6b.
Final state consumer: b958402c88c95d41c62e56679bee6f101bfa35b5ab0aa178723f80e776f07b5f.
Both live under exports/vod_enrichment/trajectory/stage1/runs/. The consumer
reuses checksum-verified raw evidence, with no decode, detection or label-based
identity rerun. Raw producer receipts and frozen references remain unchanged.

Identity segmentation now cuts geometric tracks at abstentions, conflicts,
confirmed deaths and gaps. Only consecutive unique identities supported by at
least two actual detections survive. Exact score ties abstain even at a zero
configured margin. No identity or coordinate is propagated through the break.

All twelve bundles pass contracts, with no missing exact-PTS diagnostics.
Independent video observed-position counts for R2/R13/R17 are 795/1105/962 on
270 and 389/116/265 on 274. These counts establish engineering coverage, not
accuracy. Across 100 diagnostic frames, video identity coverage is 38.56% and
known-reference life unknown fraction is 46.58%. Source- and annotation-group
strata remain separate; 270 scores are training-source diagnostics.

All 100 frozen review records have prediction_exposed=true, including records
historically grouped as blind. Historical group names are preserved, but they
must not be described as verified unexposed labels. No independent reference
accuracy or continuous ID/death/resurrection timing acceptance is claimed.

The final review page includes paired modes, real video, original PTS, missing
reasons, error/challenge jumps and aligned detector/agent/HUD evidence. Eighteen
versioned sidecars retain source-evidence hashes. Browser acceptance exercises
all twelve selections and 52 challenge/error jumps; screenshots are separately
inspected. The Stage 2 list is ordered detection, identity, HUD, registration.
Engineering completion is recorded separately from trajectory accuracy acceptance.

## Independent experiments and crop review

Run the independent detector without replay or position hints:
`python -m src.vod_enrichment.trajectory_stage1_baseline --preflight <preflight.json> --output <new-directory> --device 0`.
This verifies backup file contents and hashes, runs the detector on all 100
hash-verified original-PTS minimap images, saves predictions before opening
reference annotations, and scores source/review-group strata. Unreadable player
regions mask unmatched predictions only. Skill-confusion types remain unassessed.

`python -m src.vod_enrichment.trajectory_stage1_identity prepare-review --preflight <preflight.json> --output <new-directory>`
creates at most 30 training-source crops and a local review page. It excludes
274, 270 R13, and permanently excluded frames. Suggested identities remain
unverified until the human downloads a review record. The page permits explicit
visibility decisions and agent corrections. Corrections clear player/team
binding pending later roster reconciliation. Existing frozen references remain
untouched.

`python -m src.vod_enrichment.trajectory_stage1_identity train --manifest <human-manifest.json> --output <new-directory> --device cuda`
requires an audited manifest containing human-confirmed agent and non_player
samples. A batch containing indistinct real players must be curated into a
separate rejection/evaluation set before training; such samples cannot train
non_player. The candidate uses ImageNet ResNet-18 with a fixed backbone and a
trained classification head, masked grayscale inner texture, fixed seed and
configuration, and hashed output weights. It never changes active weights.
Evaluation, non_player rejection ablation and integration remain required
before enabling this candidate.

## New experiment policy (2026-11-04)

The new user-authorized experiment keeps 270-m1 R13 evaluation-only and all
274-m2 samples in development. The historical R13 retirement statement below
describes the old run; it does not authorize training or tuning on R13 now.
Historical exposure must still be audited before calling R13 a blind holdout.

`python -m src.vod_enrichment.trajectory_stage1 audit-samples --manifest <samples.json>`
checks an explicit `samples` array before training. Required fields are sample_id,
map_id, round_num, split (train/dev/eval), group_id, image_sha256, verified=true,
reviewer_type=human and purpose. Round/temporal groups and identical image hashes
cannot cross splits. Agent classifier rows require a known label and
visually_identifiable=true; non_player instead requires confirmed_no_player=true.
Detector rows require all_visible_players_labeled=true, and empty labels require
confirmed_no_player=true. Human review of group boundaries and crop provenance
is still necessary; metadata checks cannot establish visual truth.

trajectory_stage1_experiments.py also provides detector working-point gates and
identity coverage comparisons at a common error budget. They require a shared
evaluation digest. These helpers do not train models or replace active weights.
ResNet-18 training, independent detector baseline, rejection ablation and a new
six-round execution are not implemented by this policy addition.

`trajectory_stage1.py` exposes prepare, run, evaluate, report and check.
The CLI wiring is implemented. A successful real run additionally requires the
video runner, trajectory_stage1_adapter.py, local HUD dependencies and a runtime
configuration. CLI availability and schema checks do not imply Stage 1 acceptance.
No training, fallback, model-manifest editing or source-data rewriting occurs.

```powershell
python -m src.vod_enrichment.trajectory_stage1 prepare --stage0 <batch> --snapshot <reference.json> --backup <backup-checksums.json>
python -m src.vod_enrichment.trajectory_stage1 run --preflight <preflight.json> --config <run-config.json> --mode both --device 0
python -m src.vod_enrichment.trajectory_stage1 evaluate --run <run-directory>
python -m src.vod_enrichment.trajectory_stage1 report --run <run-directory>
python -m src.vod_enrichment.trajectory_stage1 check --run <run-directory>
```

Prepare pins Stage 0 manifest/selection, snapshot, backup receipt, active pointer,
candidate and weights. Current Stage 0 reviews must equal the frozen snapshot's
embedded reviews semantically. It persists protected_input_audit rows and calls
verify_prepared(model_root, purpose='inference'), followed by _final_candidate.
Training verification remains strict. Only existing source_batch_reviews drift
is permitted for inference; other protected inputs remain strict. The backup
receipt is pinned; this CLI does not independently rehash the entire backup.

The exact historical review file is unavailable, so the full historical review
delta cannot be reconstructed. Current history records the 274 import. See
exports/vod_enrichment/trajectory/stage1/preflight-20261104/inference-provenance-resolution.json.
The original model preparation manifest remains untouched. The retained status
preflight_passed_pipeline_unimplemented describes preflight success without
claiming the full runtime has executed or completed acceptance.

Inference inputs are rebuilt from an allowlist of video identity, roster and
round boundaries. Manual life changes, ledgers, view interruptions and reviewed
frame annotations are excluded. The overall input profile remains manual_video;
confirmed boundaries and live/pause/replay/missing spans are preserved. Confirmed
span provenance is manual_video. Life inference requires the automatic HUD reader. RIB access belongs
only in the separate assisted adapter. Roster metadata is permitted; evaluation
labels must never create identity prototypes.

The inference guard has two separate bindings: current reviews must match the
frozen reference semantically, and model preparation is verified explicitly for
inference. The permitted drift of historical source_batch_reviews does not relax
the frozen Stage 0 binding. Human life labels are excluded from the sanitized
inference input even though manual video timing and confirmed roster metadata
are allowed.

Runtime configuration has hud_options (FullReader dependency, layout, agents,
ocr) and sources keyed by map id. Each source supplies media_path,
media_sha256 and registration (rect, homography, overview_sha256). Its media hash
must equal the frozen Stage 0 manifest and the actual file. Optional video_url
is used by the review page; absent URLs default to absolute file URLs.
Optional diagnostic_pts maps round-number strings to selection metadata PTS.
Optional prototypes contain image_path, player_uid, source='video' and evidence;
prototype files and the HUD layout are hashed into run identity. The CLI
pins the inference and optional HUD worker Python binaries, Python versions and
installed distribution versions through metadata-only subprocesses. The local
HUD dependency contents are hashed, excluding Git internals and Python caches.
These identities are recomputed before resume; package versions alone do not
attest every installed package byte. The video runner also supports automatic
HUD-derived prototypes. No reference annotations enter
these inputs.

For full OCR, set hud_options.python_executable to the existing
`.venv-vod/Scripts/python.exe`, while running the CLI in the environment containing
torch and the detector. The runner uses trajectory_stage1_hud_worker.py to invoke
FullReader in that separate Python process. Frames cross the pipe as lossless
PNG; readings return as JSON. OCR diagnostics are drained separately from the
response stream. Nonmonotonic video PTS reset the worker's identity/name OCR
cache, preventing later-frame names from leaking backwards into diagnostics.
This uses the existing PaddleOCR environment without requiring torch there.
Verify the full-OCR worker canary before starting the six-round run; an OCR-off
canary does not verify this path.

The adapter API is video_bundle(sanitized_input, video_evidence) and
assisted_bundle(sanitized_input, video_evidence, source_config). Each returns a
TrajectoryBundle or equivalent dict. A both run decodes each of six rounds once
and generates both product modes from that evidence. Config, Stage 1 code, model,
preflight, device and prototype identities determine the run directory. Resume
requires an unchanged evidence checksum receipt. Interrupted unreceipted evidence
fails closed rather than silently becoming a completed round.

Baseline predictions are persisted after outputs.check passes. Exact-PTS
diagnostic bundles are persisted independently in diagnostic-predictions.json.
The frozen-predictions.json receipt pins both prediction files and the run
identity. report/check verify baseline prediction identity.
Only explicit evaluate calls pass the frozen reference to the evaluator, after
the independent diagnostic prediction hash has been verified. Evaluation scores
diagnostic-predictions.json rather than substituting baseline samples. Assisted
rounds also write assisted-provenance.json sidecars. Diagnostic times must come from selection
metadata, never annotation contents. Exact-PTS evaluation does not substitute a
nearby frame. Reported unassessed metrics remain null, not zero.

The main agent reported starting the real six-round both-mode run on 2026-11-04
in process session 35914 after the full-OCR worker canary passed. This records a
start report, not independently verified completion. During that run, leave
code and configuration fixed to their recorded identities. After process exit,
inspect the frozen receipts, run check/report/evaluate, then inspect the real
review page in the browser before making any execution or acceptance claim.

Planned rounds are 2, 13 and 17 on both maps. R13 is retired as a future blind
holdout; final-all-27 contains R2/R17 training material. Scores on this material
are development diagnostics. Reports and review pages retain stage1_complete=false;
real six-round execution, browser visual QA and formal acceptance are separate
claims and must be verified separately.


## Frozen delivery report

After evaluate, run `python -m src.vod_enrichment.stage1_delivery_report --run <run-directory>`. This post-freeze step writes quality.md, delivery.json, independent center-error diagnostics, explicitly non-independent low-frequency RIB consistency, review candidates and binds the 20 challenge windows in review.html. It never changes frozen predictions. The delivery remains a reviewable candidate: video-only identity coverage was zero in this six-round experiment, so independent trajectory capability is not accepted.


## 2026-11-04 progress audit and error review

The retained run 2d2e18669ceb4f93ef0e001a79012318f27012018405b815a783cb8116e70be5
contains all six rounds in both modes and 100 exact-PTS diagnostic frames per mode.
The retained browser log covers all 12 source/mode selections and the 20 challenge windows.
Video-only identity coverage is 0%; life accuracy is 53.4%. Assisted identity
coverage is 71.0%, conditional identity accuracy 99.8%, and life accuracy 95.4%.
Assisted RIB inputs prevent interpreting these as independent video accuracy.
The next priorities remain identity, HUD, detection and registration. No training
or label expansion is authorized by this audit.

The evaluator now records diagnostic_findings at original reference PTS, with
separate missed detections, false positives, identity abstentions/mismatches and
life unknowns/mismatches. life_unknown_fraction uses only known alive/dead
references as its denominator. Findings are generated after prediction freezing;
references do not enter inference. Delivery builds diagnostic-review-candidates.json
with round-clamped windows and mode-specific buttons alongside the 20 challenge
windows. These are review leads, not additional human-confirmed annotations.
The delivery generator no longer embeds a hard-coded passing test count.

Use .venv-smoke/Scripts/python.exe for the Stage 1 tests. The default Python
lacks OpenCV. The four Stage 1 test modules passed 59 tests in the existing video
environment during this audit. Changed code or Python identity requires a new
run; reuse original producer evidence directly, because reuse chains are rejected.
Keep the original frozen receipts intact.


Audit output: exports/vod_enrichment/trajectory/stage1/runs/f423c087ae16e8c63217750548dc84c886484bfd4353536797f7eb6ab0b3523e/.
This new run reused the original producer evidence with unchanged inference;
check and exact-PTS evaluation passed. It contains 175 error/abstention review
windows plus the original 20 challenge windows. Known-reference life unknown
fractions are 46.58% video_only and 3.02% rib_assisted. The updated page passed
headless Edge loading across all 12 selections with no video or runtime errors.
The automated browser script clicks the first challenge per selection; it does
not independently verify every diagnostic button or provide visual acceptance.
