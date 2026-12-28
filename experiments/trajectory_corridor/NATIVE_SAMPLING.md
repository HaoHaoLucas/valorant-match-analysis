# Paired native-frame sampling

`native_sampling.schedule` and `native_sampling.replay` support an offline
sampling study on a full observer round. They do not change the production
detector, weights or recovery settings. Keep the input player timeline, HUD
mapping, registration, model manifest, clip and downstream options fixed.

| Arm | Native timestamps selected |
| --- | --- |
| A | The original 15 Hz detector schedule |
| B | Every actual frame of the round |
| C | A plus valid frames near an overlap observed by A |
| D | A plus valid frames near conflicting identity votes observed by A |

The 15 Hz schedule uses the first decoded frame on or after each grid point.
No new timestamps or interpolated coordinates are created. An invalid view can
occupy an empty slot in A or B. Count valid model calls separately from
scheduled slots.

## Selecting supplemental frames

Only the unmodified A observations are used for selection. Two centers less
than 0.75 times the measured portrait diameter apart trigger C. The following
video cues trigger D.

- Two centers at the same timestamp give an unambiguous top vote above 0.5
  for the same living roster slot.
- A center's second vote reaches 0.25 and the gap between the two leading
  votes is at most 0.2.
- Consecutive sampled centers in the same native segment are uniquely
  mutually nearest within half a portrait diameter and switch between
  distinct top votes above 0.5.

Votes use the existing visual identity mass without renormalization. They are
uncalibrated roster votes, and a conflict does not establish which player is
visible. The default offline window extends 200 ms to either side of the
trigger inside its valid native segment. A life change, invalid view or time
gap that starts a new detector segment also stops the window. These are
experimental targeting choices. Freeze them before evaluating any predictions.

## Replaying one arm

Use the original 15 Hz pre-recovery `detect_bundle` or the verified equivalent
from the frozen initial evidence. The original input mapping can differ from
the final HUD mapping on the control. Retain both. Use the effective per-round
source returned by `round_source`. Recovery output in `raw.json` can contain
changed votes and derived casualty observations and is unsuitable as the
control.

Collect the supplemental measurements with the same detector, crops, portrait
and team models. Supply valid, unbound measurements in the form returned by
`trajectory_native_evidence.load_native_evidence`. The caller should attest the
archive digests, media, model manifest, effective source, and exact timestamps
before replay. Extra frames outside the selected schedule are ignored. Missing
or repeated requested frames fail the replay.

```python
from experiments.trajectory_corridor.native_sampling import replay, schedule

plan = schedule(control, source)
additional_pts = sorted(set(plan["C"]) - set(plan["A"]))
candidate = replay(control, source, initial_mapping, models, measurements, "C")
```

The candidate is an isolated input to the usual V2 recovery pass. The
original sampled records are retained exactly. The extra measurements reuse
the production binding functions and the already resolved HUD mapping.
Each arm requires its own fresh copy of the recovery context. Recovery can
still request native pixels for independent witnesses. A complete replay
without video access must provide those pixels separately.

Seal all four predictions before scoring, compare their routes at identical
original player snapshots and decoded PTS, and retain gains and losses across
the entire denominator. Score previously missed snapshots as a separate
diagnostic subset. Report any sampling disagreements, empty and invalid
frames, model call counts, wall time, and the cost of replay independently.
A shared full-frame capture permits precise call and box counts. Prorating
batch time estimates the cost of adaptive arms. Standalone throughput needs
a separate timed run.
