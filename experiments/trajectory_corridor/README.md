# Reconstructing a candidate path from visible teammates

For the upstream capture, no-decode replay and separate evaluation of
perception, association and recovery, see [Visual observations and evaluation](PERCEPTION.md).

This offline experiment reads the direct detector evidence and the frozen V2 route. It does not take replay coordinates or names from the scoring reference. It is for full-observer recordings with a fixed roster. Run the following command from the checkout with the experiment.

```sh
python -m experiments.trajectory_corridor.apply runs/capture runs/candidate
```

For an original V2 baseline, record the source directory with `--capture-evidence --no-observer-continuity`. Full observer exports otherwise include continuity repairs. Use a new destination. It receives the candidate `routes.json`, an audit with the original and candidate hashes, and a comparison viewer when a path changed. A run with no eligible window copies the original route byte for byte. The candidate retains upstream provenance. Original solver diagnostics only describe the baseline.

## Interpretation

Two runs of tracked or observed samples bracket a gap. A short cluster of weak tracked positions can be inside the gap. Search the intervening native samples for a continuous path through visible detections of the same team. The path must reach the second endpoint. Transition costs favor smooth movement, frequent measurements, crowding, and centers that another player has not claimed. The solver rejects transitions above the V2 speed limit or longer than 350 ms.

A proposed path must cover at least 75% of samples, have a close teammate at 40% or more of internal path samples, and differ materially from the baseline over time. The gates are development choices. The solver skips invalid views, life changes, protected movements, sustained direct evidence and competing windows on the same team. It keeps all original detection ownership outside the replaced slots. Every interior position is ambiguous, with support references and no direct observation claim. A teammate may supply much of the path. This is a position hypothesis and does not resolve a named identity during overlap.

## Reproducing the evaluation

The local evaluation also uses `orjson`. Place original compressed V2 outputs in `WORK/inputs/ROUND.gz`. The parent of WORK must contain the historical native trajectory archives, endpoint study and archived verification windows referenced by `evaluate.py`. Run the first command with `--prepare` once, then omit that option when reusing the pinned cache.

```sh
python -m experiments.trajectory_corridor.evaluate WORK exports/vct_2026/catalog.jsonl WORK/results --prepare
python -m experiments.trajectory_corridor.view WORK/results exports/vct_2026/catalog.jsonl WORK/comparison.html
python -m pytest -q experiments/trajectory_corridor
```

The evaluator verifies route, checkpoint and replay hashes and scores identical player times. The older archive receives the current observer-prior expiry rule on both arms. The new postprocessor runs on the resulting route. Its input contains no RIB coordinates. Each modified round gets a compressed candidate, a viewer data file and per-point comparisons. Unscoreable regions remain unverified. Keep outputs outside Git.

## Short out-and-back assignments

After the visible teammate search, the experiment checks the remaining V2 assignments for brief excursions between stable observations. Each flank must span at least 1.5 seconds and contain four observed, assigned samples. The gap before trimming must be 0.5 to 10 seconds. A short run must reach at least 10 plot units from both endpoints. A nearby observation can shorten the interval. The chosen endpoints must be at most 14 plot units apart and reachable within the speed budget.

The experimental pass requires registered map artwork, rejects invalid views and protected movement or life transitions, and excludes the first pass's repairs. It follows a map bridge when one is available, otherwise it checks the sampled straight line against the map surface. Positions are interpolated estimates with ambiguous identity. The run-level method identifies the pipeline. Inspect each frame's method to distinguish `visual_team_corridor` from `bounded_excursion_bridge` and each audit window's `kind` for excursions. A smoother path can still cut off a real turn.

## Evaluating a larger archive

Freeze cohort membership and hashes before scoring. The lock is a JSON object with two mappings. `cohorts` maps each round key to `development`, `new_round` or `new_series`. `sha` maps the same keys to the SHA-256 of each uncompressed baseline route. Under ARCHIVE each ROUND directory contains done.json, receipt.json, routes.json.gz and feed.json. The catalog resolves the map replay files. Run from the checkout so registered minimaps can be checked.

~~~sh
python -m experiments.trajectory_corridor.expanded ARCHIVE freeze.json catalog.jsonl wide
python -m experiments.trajectory_corridor.expanded ARCHIVE freeze.json catalog.jsonl detector --mode detector --additional detector-keys.json
python -m experiments.trajectory_corridor.supplement ARCHIVE wide catalog.jsonl windows.json
python -m experiments.trajectory_corridor.pre_anchor ARCHIVE freeze.json wide catalog.jsonl early.json
~~~

The default archive pass tests only the short excursion rule. The detector subset needs a preselected JSON list under the keys field and a matching additional/ROUND directory with receipt.json and raw.json.gz. It runs both passes using retained native detector IDs from the matching archived capture. Count this subset once. Restrict the lossy retained mode to development diagnostics. The selected observations in a route omit unassigned centers, which can change the path search.

The main score is bounded by matched kill times. The two supplemental tools extrapolate that offset and require at least six other players and at least 75% of available peer snapshots within 100 ms to have baseline error at most three plot units. Each player contributes at most once. The windows report measures changes outside the anchors under three offsets. The early report includes all non-development rounds before the first aligned kill, including missed severe deviations. These diagnostics overlap. Keep them separate from the main score and report regressions together with improvements.


## Opt-in motion checks

Run the revised path search against a separate capture directory.

```sh
python -m experiments.trajectory_corridor.apply runs/capture runs/motion --revised
```

The default command above keeps the original experiment. Neither command changes production V2. Both require a native V2 capture and its matching receipt. A repair remains a hypothesis even when the position agrees with a later observation.

The revised pass retains the shared corridor solver, then checks the following evidence.

* A teammate path sometimes crosses the reappearance point twice. Near a supported end, the candidate tapers into the original V2 interpolation. This requires a single bracket, a valid map surface and a continuous speed-limited transition.
* Several brief identity assignments may pull a player away and back. Shorter credible brackets have priority so that real turns remain in the trajectory. Long gaps require stronger evidence of an outlier.
* Repeated identity votes can coincide at distant positions. The detector pass checks concurrent votes at distinct times or several nearly stationary, low-confidence groups separated by sharp jumps. It requires a connected alternative on the same team. The audit identifies these windows as `concurrent` or `fragmented`.
* At a missing left boundary, an isolated weak detection can influence earlier priors. The `reacquisition` pass requires a visually supported approach to the later anchor, including earlier competing identity evidence. It refuses unsupported jumps and marks the entire replacement as ambiguous extrapolation. It cannot recover an arbitrary camera gap.

The detector passes need the original detections. A teammate's detection ID is supporting context only. Replaced positions do not claim ownership of that detection. Check the count of displaced direct assignments and inspect the video before treating a correction as confirmed.

## Paired scoring

Use the same V2 archive for both arms. Each archive subdirectory is a round ID with `done.json`, `receipt.json`, `feed.json` and `routes.json.gz`. The completion manifest must pin the three file digests. The freeze file contains a `sha` object mapping round IDs to the SHA-256 of the decompressed route. The selection file maps a subset of those IDs to cohort names. References are original replay JSON files named by map ID.

```sh
python -m experiments.trajectory_corridor.paired ARCHIVE REFERENCES FREEZE.json SELECTION.json DESTINATION --capture DETECTORS --workers 4 --shifts 0 -500 500 --export
python -m experiments.trajectory_corridor.summarize DESTINATION
```

Choose one input mode and an empty destination path that does not yet exist.

* `--capture DETECTORS` reads a round's pre-solve `raw.json.gz` and `context.json` with the initial digest, registration, relocation and feed evidence. Repeated OCR readings can differ in their last score decimal by up to 0.0001. The event identities and timestamps must agree.
* `--additional DETECTORS` uses older matching receipt and raw evidence pairs. It filters derived detection IDs. Keep this mode separate from pre-solve captures.
* `--cached` reads the historical pinned cache prepared by `evaluate.py` in place of the normal archive. Its reference hash and synchronization must agree with the original run.
* Omitting all three options runs only the excursion check on retained direct centers. It cannot recover discarded hypotheses or test the full detector pass.

Both candidate routes are built before scoring. The incumbent is the shared corridor plus the original short excursion pass, where the input permits them. Scores are paired to the V2 route with expired observer priors withheld. The strict window runs between the first and last reliable kill anchors. Earlier points require agreement from the other players on the fixed baseline and are diagnostic. Shift tests can change which points qualify. Report the denominator for each shift.

The per-round JSON contains eligibility, gains, losses, remaining severe deviations and the changed samples. The summary command joins both arms by player, raw replay timestamp and actual video PTS. It accepts multiple disjoint result folders and rejects duplicate rounds. Compare both the threshold counts and continuous distances. A development cohort selected for prior errors cannot estimate generalization.

## Offline alignment

The round clock matches a victim only when that victim appears exactly once on each side. It uses the replay death time and killfeed PTS. It never reads the positions being evaluated. The default `--clock-mode legacy` retains replay anchors within 500 ms of the median offset and requires distinct replay times. Its historical `sync` object still contains the effective offset and the inclusive first and last replay anchors.

The optional `--clock-mode consensus` requires a unique largest group of offsets spanning at most 500 ms with more than half the matches. It recomputes the median within that group and rejects reversed anchors or zero time spans. Check the per-round `clock` entry for rejection reasons, support counts and timing residuals. A low residual indicates agreement between kill timestamps. It cannot establish the delay between the killfeed and the minimap.

```sh
python -m experiments.trajectory_corridor.paired ARCHIVE REFERENCES FREEZE.json SELECTION.json DESTINATION --clock-mode consensus --minimap-delay-ms 300 --shifts 0 -200 300
python -m experiments.trajectory_corridor.summarize DESTINATION
```

The target PTS is `replay_ms + feed_offset_ms - minimap_delay_ms + shift_ms`. Delay defaults to zero. In this example the three targets precede the fitted killfeed time by 300, 500 and 0 ms respectively. Choose a single delay before evaluation. The shift grid is diagnostic and leaves the stored clock and route unchanged. Both scoring arms share the same clock. The summary rejects mixed policies and shift grids.

## Checking the round against the HUD countdown

The optional `paired --countdown-guard TIMERS` flag checks the selected
feed clock before either route is scored. Capture the live action timer
independently of the replay events. Supply one capture per video, named
`TIMERS/<media_sha256>.json`. Use the exact archive round IDs as keys
in the starts file. Each value is a coarse opening PTS in milliseconds.

```sh
python -m experiments.trajectory_corridor.countdown_capture VIDEO ATLAS.npz STARTS.json "TIMERS/${MEDIA_SHA256}.json"
python -m experiments.trajectory_corridor.paired ARCHIVE REFERENCES FREEZE.json SELECTION.json DESTINATION --countdown-guard TIMERS --minimap-delay-ms 300
```

Set `--rect X Y W H` on the capture command for a nondefault HUD layout.
The fit needs at least six stable countdown transitions. The start hint
only selects the search window. If the trajectory starts late, verify
that the preceding second of the timer recording shows live play, since
the trajectory has no cut flags for that second. In the trajectory
window, missing frames, cuts and nonlive footage suppress timer readings.

The selected feed clock must map the replay action start within 500 ms
of the fitted timer origin, with strictly more than half of the unique
victim pairs supporting the feed fit. A failed fit or weak evidence
produces a null sync and no scored snapshots. A missing or mismatched
capture aborts the run. Per-round clock receipts retain the capture
hash, timer origin, transition count, signed residual (feed projection
minus timer origin) and rejection reason. The guard leaves accepted
offsets and anchor ranges unchanged. Timer and minimap layers can have
different delays, so the residual measures agreement with the HUD only.

## Clock sensitivity on matched snapshots

For multiple shifts including zero, `paired` writes `matched_main` for the current candidate. The summary reports these totals under `SHIFT/main/matched`. The ordinary per-shift scores still show each arm's own coverage. To compare different clock policies on a frozen route, use `clock_audit.compare_clocks` with a mapping of names to `ClockPolicy` values and an explicit baseline key. It reports each policy's coverage and the intersection across all policies. A rejected round contributes no common samples.


The standard shift sweep changes video coverage at the edges of a clip. To compare the same target samples at each offset, call `sensitivity.sweep` separately on each frozen round. Pass the replay data, round, exported video frames, unmodified result of `align` and a list of offsets in milliseconds containing zero. For example, use `sweep(replay, rnd, frames, sync, [-500, -250, 0, 250, 500])`.

Only player and timestamp pairs present at every shift enter this comparison. Each shift selects the nearest decoded frame within 75 ms, preferring the later frame on a tie. An invalid nearest frame excludes the sample even when a more distant frame is valid. Missing positions remain in the common denominator. The paired distance sums cover points available at both zero and the tested shift. Divide those sums by `paired` for mean error. A negative offset samples an earlier frame. This analysis can diagnose clock bias. It does not establish a universal clock correction for another broadcast. Keep any development choice fixed across evaluation rounds and do not pass scoring coordinates to inference.

## Per-video delay experiment

Use the original V2 archive and the unmodified detector captures from the same inference run. The adaptive command takes a frozen JSON mapping from round ID to six SHA-256 values. The fields are `route` for the decompressed route, `raw` for the decompressed pre-solver capture, `context` for its context.json, `receipt` for receipt.json and `feed` for feed.json. Also include `replay` for the original replay file. Freeze the entire selection before scoring.

```sh
python -m experiments.trajectory_corridor.adaptive ARCHIVE CAPTURE REFERENCES FREEZE.json RESULTS.json
```

Calibration groups rounds by video SHA-256. For each unique named victim the estimator looks for a sustained disappearance in the pre-solver minimap detections around the first killfeed reading. It requires a visible portrait on at least three of four ticks followed by at least three ticks of absence. Cuts, invalid native frames, large sampling gaps and detector outages invalidate the observation. Detector segment IDs can change when another player dies. A change alone does not imply a cut. No death-truncated route, replay location or evaluation score enters this fit.

The median gap estimates the relative timing of two video signals. To align to replay snapshots, this experiment adds a fixed 150 ms development correction and clips the total to 200 through 500 ms. With fewer than five observations, fewer than two contributing rounds or median absolute deviation above 150 ms it falls back to 300 ms. These are experimental settings. The fit pools all selected rounds of a video, including later rounds, so it is suitable for offline analysis only. The command loads scoring references after calibration.

Compare `summary.common` for the original, fixed 300 ms and adaptive arms on the intersection of eligible snapshots. Inspect `summary.coverage` separately for lost or gained coverage. The motion comparison in `summary.motion` uses the individual clock's own eligible samples before and after the optional repair. Do not compare the motion counts directly across different clocks. Use the per-round audits to distinguish missing observations, timing changes and identity errors.

## Independent event and snapshot clocks

Both adjustments are opt-in and leave the route, feed anchors and default scoring unchanged.

Use `--event-precision` with `countdown_audit` or `bound_archive` to add `event_timing` to each round in the clock receipt. For a resolved round, add `offset_ms` to an event's round time to obtain video PTS. A clean feed spanning at least two seconds and at least eight consistent HUD countdown transitions can support a separate event offset. The maximum edge residual must be at most 75 ms and the median absolute deviation at most 20 ms. Check `source` for countdown, baseline or unresolved. Existing scoreboard and round rejections still apply. This offset is for HUD events only.

Use `--snapshot-precision` with `adaptive` to compare the adaptive clock with a bounded correction on the same frozen route before motion repair. For each victim killed exactly once, the last snapshot containing that player and the following tick bound the apparent sampling delay relative to death. The estimate requires at least four witnesses, a compatible opening pair of snapshot ticks and a lower bound between 200 and 600 ms. Opening rounds and ambiguous evidence retain the baseline. The experimental 200 ms feed allowance accounts for presentation and detection. The correction subtracts only the part of the estimated total delay that the adaptive clock has yet to account for.

The correction tapers to zero near cuts, sampling gaps, life transitions and breaks in position availability. Each player at the same replay timestamp uses the same nearest decoded frame. No replay coordinates enter calibration. In `snapshot_comparison`, inspect `timing` per round and `reasons` in the summary. Compare `strict/prior` and `strict/updated` between the first and last feed anchors. The diagnostic `wide` comparison includes eligible snapshots before the first anchor. Check `considered` against `eligible` for coverage changes and divide each error sum by `paired` for mean position error. These distances cannot measure absolute timing error in milliseconds.

### Paired portrait timing

Use `--portrait-precision` with `adaptive` to measure the incremental change from the guarded snapshot clock. Select only one timing comparison per run.

```sh
python -m experiments.trajectory_corridor.adaptive ARCHIVE CAPTURE REFERENCES FREEZE.json OUTPUT.json --portrait-precision
```

The new arm uses only unique victims whose killfeed observations agree with the existing clock fit. Each observation maps its own replay death to a sustained portrait disappearance in the raw detector frames. Pairing by victim cancels the sampling delay of that particular banner. The fit requires agreement across deaths spanning at least two seconds. Existing late-snapshot corrections and unresolved rounds are preserved.

The replay's full map supplies an offline timing signature. At least three non-opening rounds and at least one third of non-opening rounds with snapshots must begin with a snapshot at exactly zero to qualify for the repeated-reset model. Its empirical phase candidates are −20 ms, the first tick minus 20 ms for a delayed reset, and 95 ms for supported map openings. Only a unique phase consistent with at least four victim disappearance intervals is accepted. Two closely agreeing portrait observations can suffice for these maps. Other maps need at least three consistent observations, independent evidence of delayed sampling and a discrepancy of at least 100 ms. The applied shift leaves a 25 ms allowance for detector sampling and uses the same continuity boundaries as the guarded clock.

Inspect `portrait_comparison` in each round and in the summary. The per-round `timing` and `portrait_timing` receipts give the prior and updated shifts relative to the adaptive offset. The latter also reports the phase, portrait offset, support and reason when available. The raw portrait offset is an intermediate estimate. Use the bounded shift and frozen boundaries for sampling. Neither the event clock nor the exported video route changes.

### Additional portrait evidence

Use `--portrait-witnesses` alone with the same frozen inputs to compare against
`--portrait-precision`. Inspect `witness_comparison` and its per-round
`witness_timing` receipt. Established portrait corrections stay fixed.
For other rounds with a supported snapshot phase, the second pass searches
the raw roster for unique deaths near the frozen feed clock. A loss needs
three strong sightings in four ticks followed by four clear absences.
At least one supporting victim must also have a matched feed anchor.
Require a majority spanning two seconds, with at least three votes or two
closely agreeing votes on maps with repeated zero resets.

This can refine a late-snapshot correction when the remaining discrepancy
exceeds 75 ms. The adjustment leaves 25 ms of sampling uncertainty. All
scoring uses the existing anchor boundaries. Replay positions enter only
after the timing decision.

### Calibrating the witness clock

Run `adaptive` with `--portrait-calibration` alone to compare against
`--portrait-witnesses`. The `calibration_comparison` receipt includes
`witness_timing` and `calibrated_timing`. It uses the same native frames,
reference timestamps and continuity boundaries as the earlier comparison.

On regular resets, if the observed portrait offset minus the snapshot
phase calls for sampling at least 25 ms earlier than the witness clock,
allow 25 ms for late portrait disappearance. Limit the additional advance
to 75 ms. For a proposed move to a later frame, retain the previous
portrait clock when two independent spike badge losses bracket that clock
at a carrier death and a plant by a different player. Each transition
requires three named sightings, four absences and uninterrupted video.
Both rules are experimental. They leave repeated zero-reset streams alone.

An `insufficient_replay_span` rejection can still have an `event_only`
receipt. Two or more unique named banner matches must agree on the offset
within 50 ms and span every death over at least two seconds. Require
every other victim (at least two) to disappear independently within
100 ms of the frozen prediction. Repeated deaths, missing identities,
cuts and prolonged gaps invalidate the interval. Read the inclusive
round-relative bounds in `calibrated_timing.event_window`. This estimate
does not change the rejection, add trajectory samples or enter source
delay calibration as an accepted clock.

## Freezing native frames for identity supervision

This optional path reuses a video-only V2 capture. It keeps the time of the
banner entrance, first readable name, game event and sampled player position
separate. A repeated OCR read can support the same banner. A replay, gap or
unconfirmed transition can leave a banner unresolved. The original life
timeline and default scoring remain unchanged.

Verify the capture, receipt, source config, countdown and original replay
against a previously saved manifest. Obtain `map_id` from the catalog entry
for that replay. Supply the parsed `raw.json`, `routes.json`, `receipt.json`,
the `replayData` object, and the output of `countdown_capture`. Calibrate
the event latency and snapshot phase budget on separate training series.

```python
import json

from src.vod_enrichment.killfeed_onset import banner_episodes
from src.vod_enrichment.trajectory_clock import ClockPolicy
from experiments.trajectory_corridor.banner_snapshots import align_banner_snapshots
from experiments.trajectory_corridor.native_supervision import native_supervision_frames

source = json.loads(config_path.read_bytes())["sources"][map_id]
rid = receipt["round_uid"]
timer = dict(countdown["rounds"][rid], round_uid=rid,
             media_sha256=countdown["media_sha256"])
alignment = align_banner_snapshots(
    raw, route, replay, banner_episodes(raw, source), timer,
    baseline_receipt=receipt, reference_map_id=map_id,
    policy=ClockPolicy(latency_ms=event_latency_ms),
    phase_latency_ms=phase_budget_ms,
)
if alignment["sync"] is not None:
    for result in native_supervision_frames(
        raw, route, replay, alignment,
        reference_map_id=map_id, config_path=config_path,
    ):
        consume(result)
```

Keep the alignment receipt for every candidate. The frozen route supplies
the discontinuities used for snapshot phase. Changing its breakpoints can
move the chosen frame even when the event offset stays fixed. A rejected
clock returns an audit reason and no windows. Each accepted tick retains
original event indices, target time, actual decoded PTS and the surrounding
timestamps. `dt` measures frame selection error. Absolute synchronization
uncertainty can remain unknown. Position labels always come from the original
RIB snapshot. The banner reader and crop extractor apply the capture's
round-specific layout before using its registration or HUD geometry.
Identity supervision requires a full observer minimap. An explicit replay
or cut veto also applies to a casualty record without a detector center.

The snapshot phase adjustment selects the native frame. The event clock
then dates that frame for the life check. The player must be alive at both
ends and throughout the interval, in either time direction. A death,
return or unknown state blocks both weak identity labels and crop votes
for that player. The original snapshot coordinates remain available.

Each slot records geometry independently of visible identity. Only use
`identity_target` when `identity_weight` is nonzero. Isolated color-supported
slots on the measured layout are weak labels. Crowded slots require independent
reads of the exact native crop and an unambiguous team and roster binding.
Pass all votes, including abstentions, through `reviews`. Each vote names its
reader, detection ID, PTS, native BGR crop SHA-256, status, agent and team color.
Keep unresolved slots out of both the identity loss and background negatives.
For one tick, pass its original `window["t"]` without rounding.

## Reviewing a contested interpolation endpoint

```sh
python -m experiments.trajectory_corridor.mirrored_brackets ROUTES.json CONFIG.json REVIEW.json
```

Use the original V2 observer routes and corresponding video source config.
The command writes a new review file with input hashes. It leaves observations,
life states, default routes and clocks untouched. Each proposal gives the
player, opposing player on the same agent, supporting teammate, endpoint
times and estimated positions at valid native frame times.

Look for a long ambiguous interpolation that ends on an opposing portrait.
The opponent needs independent observations on both sides of the contact.
The missing player must reappear too far away for ordinary movement, with
exactly one continuously tracked teammate near both outside anchors.
Exclude Bind and agents with teleport mechanics. The estimate follows
the local group around that teammate, with a speed limit of eight plot
units per second and fixed outside anchors. Isolated invalid minimap
frames receive no point. Cuts, replays and extended gaps veto the proposal.

These hypotheses are for visual review. Players can split from a group,
and the estimated path has no wall collision check. Keep the original
timing boundaries when comparing the two paths on raw replay snapshots.

## Reviewing independent position estimates

```sh
python -m experiments.trajectory_corridor.recovery_review RUN CONFIG.json REVIEW.json --position-tracks TRACKS.json
```

Use this option only when every candidate already belongs to a player and
the underlying estimator allows individual samples to be dropped. Keep
identity assignment, detection ownership and whole-path hypotheses in
their original solvers. Omitting the option preserves the existing review.

The proposal file must use the same round and SHA-256 digests as the
original capture. For example, a point supported by two direct samples
has the following form.

```json
{
  "round_uid": "123-m1-r001",
  "capture": {
    "receipt.json": "<receipt digest>",
    "raw.json": "<raw digest>",
    "routes.json": "<routes digest>"
  },
  "matched_replay_positions_used": false,
  "tracks": [{
    "rule": "temporal_estimate",
    "player_uid": "123-m1-42",
    "points": [{"video_ms": 1040, "position": [33.2, 62.1], "anchor_ms": [1000, 1080]}]
  }]
}
```

List actual native timestamps in increasing order per track. Include all
supporting observations of that player in `anchor_ms`. Omit this field for
an independent estimate without such dependencies. Supply only video-based
proposals. The digests verify the capture binding. Verify model provenance separately.

Each supporting anchor must retain its original position and a direct
observation for this player. The original detection can veto that binding,
including through team, named POV or player exclusions. A second direct
owner of the same detection in the raw capture or the solved route also
blocks dependent points. A group may reference a center for context
without claiming it directly. A missing detector record in a partial
archive provides no extra evidence and cannot cancel an explicit veto.

The reviewer runs the cross-round check first and reserves accepted and
invalidated slots. It keeps earlier observations and explicit vetoes intact.
Conflicting estimates at one player-time abstain. Equal votes count once.
For each player, dynamic programming keeps the largest feasible subset,
checking the resulting path on both sides of every change, including
short gaps up to the V2 motion horizon. It generates no intermediate points.
Ties prefer earlier timestamps. The review retains the proposal file digest,
source track indices, split accepted and rejected spans, and per-point
disposition counts. Coverage alone does not measure identity or position
accuracy. Compare both with the same frozen evaluation times.

For a nonempty batch the final check also records any new over-limit
joins against the original route in `review_joins`. A `withheld_prior`
entry masks the minimum number of unprotected `prior_only` samples in
`invalidated_positions` while keeping the two ends within the motion
horizon. The original capture stays available as evidence for the earlier
review. Masking a prior creates a gap and provides no new identity evidence.
An `unresolved` entry retains both values for inspection. Always examine
these original joins and the ages of their supporting detections.

## Abrupt motion experiment

```sh
python -m experiments.trajectory_corridor.apply RUN DESTINATION --revised --discontinuities
```

The independent `--discontinuities` switch checks continuous video with a single life segment. An unclaimed portrait sequence can advance a stale Omen reacquisition or interrupt an unsupported Phoenix path. For long gaps near the registered Bind transfer from B Long to A Lobby, the experiment requires named evidence near both ends and at least two different teammates observed crossing the same gate. It uses the last peer arrival as a provisional boundary. The true crossing time remains uncertain.

Changed estimates are ambiguous, never take ownership of another detection and mark the transition with `break_before`. The audit records affected windows and the estimated split. There is no verified cast or displacement claim. The adaptive evaluation runs this check directly on expired-prior V2 output, independently of the earlier motion experiment. No production setting changes.

## Static map symbols

Run `trajectory_evidence_replay` with [the static-marks switch](../../docs/TRAJECTORY_EVIDENCE.md#controlled-experiments)
on a captured round. This offline experiment uses the original V2 route and
the original detector observations. No replay coordinates or clock estimates
enter the mask. The default pipeline is unchanged.

A candidate symbol needs at least 95 visible ticks spanning 25 seconds and
17 distinct one-second bins, with weak detector and visual identity support.
A qualifying player must jump to the same symbol twice and away twice.
A jump spans more than 15 map units in less than 3.5 seconds between measured
positions. Invalid views, death, life segment changes and verified movement
events interrupt the comparison. Additional symbols require at least one
jump in each direction by an already qualifying player.

In the isolated replay copy, suppress identity votes for qualifying players
within 1.65 map units of any of these symbols. This prevents reassignment
from one symbol to another. Keep the boxes, other identities, shared detections
and named POV evidence. Apply the same guard to portrait lookback, including
both newly created and reinforced observations. Re-solving can change other
tracks through joint assignment. A qualifying player can genuinely cross a
symbol, so inspect individual changes before considering wider deployment.

`comparison.json` and the receipt include `static_marks.sites` with candidate
centers, support counts, median visual scores, players and directional jump
counts. `masked_votes` counts changed detection/player pairs across the two
score tables. `rejected_portraits` counts vetoed lookback proposals.

For evaluation, freeze the baseline before inspection. Compare the same
snapshots and clocks on both sides. Track lost positions, newly severe errors,
and changes to unaffected players. Report samples before the first clock
anchor separately. The thresholds were developed on previously inspected
footage and need validation on new series.

## Paired observer evaluation

Freeze a series-disjoint selection before scoring. Keep each round's media,
detector archive, registration, named roster and reference replay digests in
the selection. Store video files by basename. Prediction requires only the
frozen observer evidence, map assets and video. Keep reference positions out
of the prediction process.

When input files live on removable storage, stage them on an independent
local volume before running multiple workers. This command reads one source
file at a time, verifies each checksum and reuses verified files on restart.
The default rate is 8 MiB/s. Rate limiting does not repair storage failures.

```sh
python -m experiments.trajectory_corridor.stage_archive ARCHIVE CAPTURE MEDIA selection.json cache --mib-per-second 4
python -m experiments.trajectory_corridor.replay_archive cache/out cache/initial cache/clips selection.json runs/current --workers 1
```

Run the second command at each revision with its own output directory. The
selection must be byte-identical. Each run stores a protocol, per-round
checksums and a final predictions manifest. Preserve the code digests before
examining scores. Obtain scoreboard receipts from the registered videos and
keep countdown readings separate from matched kill-feed clocks.

```sh
python -m experiments.trajectory_corridor.bound_archive cache/out cache/initial REFERENCES TIMERS runs/current runs/comparison --selection selection.json --scoreboards SCOREBOARDS --expected-code CURRENT_DIGEST --baseline-predictions runs/previous --expected-baseline-code PREVIOUS_DIGEST
```

Omit both baseline options to compare against the captured route. In a
two-replay comparison, an unchanged round on either side always resolves to
the original capture. Both arms must preserve its media, player roster, frame
grid and life timeline. The report includes the baseline manifest digest,
protocol, code digest and whether the runtime libraries match. Use a fresh
output directory when changing any input. Clocks and snapshot rows are bound
before positional scoring. A separate `--links` receipt can supply verified
video-to-replay round mappings.

Read `scores.json` for the paired counts and exclusions, `effects.json` for
series-level bootstrap intervals and `audit.json` for native-frame changes,
jumps and clock sensitivity. Accuracy uses a point error of at most 3 units on
the 0–100 plot. A severe error is more than 10 units from both adjacent
reference segments. Missing positions remain in the eligible denominator.
Report gains and losses for both metrics and for coverage. Separate the
opening, the interval bounded by matched events, the countdown supplement
and the extrapolated tail. Recompute at ±100 and ±250 ms before attributing
a change to tracking. Preserve unscored rounds in the inventory.
