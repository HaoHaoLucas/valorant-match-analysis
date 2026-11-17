# Frozen visual path fusion experiment

This standalone CPU experiment selects existing exact-PTS detector/CoTracker
proposals within frozen windows. It never synthesizes coordinates, extrapolates,
changes identity or life, promotes source categories, or edits prior-only, null
or unknown-source outputs. Conditional unknown-life positions can participate
within their unchanged continuous scope. Death, revival/life-segment, round,
conditional-life, invalid view/cut and gaps over 300 ms split optimization paths.
One immediate native baseline frame outside each window is included as a fixed
endpoint when valid and in the same scope. It cannot select an outside proposal
or emit a patch; entry/exit joins therefore participate in the path objective.

The preregistered policy retains baseline, detector and tracker as separate
candidates. Detector proposals require matching UID binding, score >= 0.9,
margin >= 0.2, strong-agent evidence and a unique visual evidence ID. Tracker
proposals require frozen-direct seeds and dual-chunk consensus. Seed consensus
does not prove identity or provide independent visual identity evidence.
Duplicate proposal cells fail; a visual evidence ID bound to multiple players
quarantines all conflicting proposals. Coincident distinct observations remain
valid because players can overlap.

Assigned direct observed positions with observation IDs and human-confirmed
positions remain fixed. A group-shared proposal must lie inside the original
union of inferred uncertainty polygons. This is deliberately a narrow geometry
gate, not a claim that these regions are truth. Outside proposals are counted
and rejected; this experiment cannot use all additional visual evidence and does
not expand regions or perform extreme/no-anchor recovery.

Distances are explicitly **plot-percent units**, not native pixels. The default
scales are not claimed transferable spatial calibrations. No universal 415 px
map assumption is made. Baseline emission costs are 0.9 tracked, 1.1 interpolated,
1.4 extrapolated and 1.8 group-shared. Detector emission starts at 0.25 plus
0.5*(1-score); tracker starts at 0.45. Each proposal adds 0.1 times squared
baseline displacement / 0.75, capped at 4 before weighting. If both proposals
exist, add 0.4 times squared disagreement / 1.5, capped at 3. No positions are
averaged. Corroboration is model agreement, not independent identity proof.

Second-order dynamic programming uses actual elapsed seconds. Adjacent speed
cost is 0.05 times squared speed / 18, capped at 4 before weighting; changing
candidate source costs 0.03. Curvature uses velocity difference multiplied by
the smaller adjacent elapsed time, divided by 0.35, squared and capped at 2,
then weighted by 0.35. Capped costs permit sharp turns and jumps when visual
evidence supports them; no maximum speed or navmesh is assumed.

All variants share exact baseline eligibility, fixed anchors and geometry/identity
gates: fusion, detector-only path, tracker-only path, no-temporal and
naive detector-priority then tracker-priority selection. Single-source controls
recompute candidates and emissions with the other source entirely absent. They
therefore use no cross-source disagreement reliability or positions.
No-temporal removes all path penalties. Naive priority ignores emissions and
path penalties after gates. All outputs freeze together before reference scoring.

Run `python -m src.vod_enrichment.trajectory_path_fusion --windows WINDOWS.json
--detector DETECTOR.jsonl --tracker TRACKER.jsonl --output NEW_DIRECTORY
--windows-sha256 HASH --detector-sha256 HASH --tracker-sha256 HASH`.
Outputs are sparse position patches; missing cells remain exactly baseline.
The receipt freezes policy, module, all inputs and all variant output hashes.
The CLI verifies declared hashes and baseline hashes from the window manifest,
rejects overlapping windows, and checks every input plus module/policy again
after the run. Missing layout or registration validity is rejected. Curvature is
a sampling-dependent positional regularizer, not measured physical acceleration.
These are previously exposed development inputs, not blind independent video
acceptance; continuity statistics are diagnostics, not trajectory truth.
