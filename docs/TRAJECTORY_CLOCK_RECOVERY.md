# Additional timing evidence from broadcast HUDs

The clock recovery audit is an optional second pass over a frozen trajectory
experiment. Run it after `experiments.trajectory_corridor.bound_archive`. It
uses the original replay round numbering, verified scoreboard, video and feed,
and writes a separate file. The route solver, recorded kill feed, identities,
life intervals and primary score denominators stay unchanged.

```sh
python -m experiments.trajectory_corridor.clock_recovery_audit \
  predictions/predictions.json primary/clocks.json diagnostics/clock-review.json \
  --archive capture/out --capture capture/initial --references references \
  --timers countdown --scoreboards ordinals --videos clips --atlas timer-atlas.npz
```

Supply one `--atlas` per original timer atlas. The reader selects the matching
file by digest. Supply the same `--links` file if the primary freeze used an
explicit round binding. The video folder contains one `<series>.mp4` per
recording and the timer and scoreboard directories contain the corresponding
`<series>.json` files. A new or changed capture needs its own freeze.

## What can change

* **Continuous banner.** A second OCR episode can represent a banner that
  stayed on screen. Require two readings per episode and a visual chain of
  victim name, portrait, faction and opposing graphic. An actual contradictory
  crop breaks the chain. A verified full six-row stack can also hide a seventh
  entry. Only a native, uninterrupted append linked to two later readings
  can replace that specific outlier time. Every remaining pair must agree
  with the refit and an independent calibration from at least two rounds.
* **Resumed countdown.** Require a continuous run of stable countdown
  transitions after a view interruption. Check the original blocked deaths
  again. Stop at a phase change, a missing clock, a freeze or another break.
  The decimal red timer may confirm the endpoint of a regular countdown.
  It cannot establish the time origin.
* **Inset countdown.** When every original appearance was blocked, estimate
  the width of an upper-left inset from the two scoreboard graphics. Track
  the banner at native frame rate as the layout changes. An earlier view of
  the same banner can veto an inconsistent match. A previously unnamed row
  requires agreeing references from two other disjoint rounds of the same
  recording. This can support a short opening interval only. Keep zero clean
  kill anchors when all votes were blocked.

The audit replays the original verdict and every same-map substitution before
reporting secondary decisions. The substituted row and tested video round
are excluded from calibration. Read `summary.tested`,
`summary.accepted_wrong`, and each round's `accepted_wrong` before using a
result. A veto or an unverified row provides no new evidence. An unchanged
primary verdict has method `original`.

Report intervals supported by feed anchors separately from the portion before
the first anchor. For a countdown interval compare only samples between
`first` and `last`. A bounded timing decision does not establish the exact
death time behind a cut, distinguish simultaneous events, recover missing
snapshots or validate the trajectory itself. Keep exploratory timing results
separate from the original paired comparison.
