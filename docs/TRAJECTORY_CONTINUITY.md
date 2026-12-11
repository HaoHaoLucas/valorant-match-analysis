# Native identity continuity and video diagnostics

The V2 `score-routes` report includes `continuity` and frame-level `named_reviews`.
Use the independently named targets described in [TRAJECTORY_V2.md](TRAJECTORY_V2.md).
For an occlusion delay measurement add `"after_occlusion": true` on the first
independently readable target after the overlap. The metric starts at this
reviewed timestamp. It cannot recover an unobserved instant of separation.

Only consecutive named reviews for a player within 350 ms in a valid live view
are compared. A native cut, invalid registration, death, life change or missing
name at a review breaks the sequence. An anonymous-only packet has zero samples
and null longest runs. A switch requires two adjacent unambiguous assignments
to different output UIDs. A fragment counts a return to assignment after
missing, unassigned or ambiguous samples. Recovery measures time from the
first non-correct sample after a correct assignment until the next correct
assignment. Unresolved losses and marked exits are censored separately.
Correct and wrong spans measure last minus first sample, including zero for
a singleton. All durations are sampled estimates in milliseconds.

Call `trajectory_continuity.input_quality(raw)` immediately after the native
detector, before adding inferred observations. It counts registration flags
on all frames, per-player life states on valid frames, empty detection samples
and runs. It flags no confirmed living player, missing or failed registration,
absent or wholly empty detector samples, and runs of at least three empty
samples. Inspect warnings before accepting a benchmark. They do not alter
the recovered route or prove a cause such as a bad HUD template.
