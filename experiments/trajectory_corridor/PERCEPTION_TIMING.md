# Auditing native HUD timing and map registration

These offline checks leave the capture, clock configuration, weights and
routes unchanged. Use the original video, raw capture, capture configuration,
video-only banner episodes, countdown readings and the matching replay round.
Pin their digests before scoring. Keep previously inspected series in the
regression cohort and include rejected inputs in the coverage table.

## Held-out event timing

Use the policy fixed on a separate calibration cohort. Resolve replay map
identity and roster before supplying `rnd`. It must be one original
`replayData.rounds` entry. The countdown belongs to the same round and
media as the capture. Use the same live readings and preroll as the baseline.

```python
from experiments.trajectory_corridor.perception_timing import (
    held_out_banners, state_changes,
)
from src.vod_enrichment.trajectory_banner_clock import banner_evidence
from src.vod_enrichment.trajectory_countdown import observe_clock

evidence = banner_evidence(raw, episodes)
observed = observe_clock(
    media_sha256=evidence.media_sha256,
    round_uid=evidence.round_uid,
    readings=readings,
    start_ms=start_ms,
    feed=evidence.feed["events"],
    frames=raw["frames"],
    roster=raw["roster"],
    policy=policy,
    timer_preroll=True,
)
folds = [
    row
    for radius in (0, 5000, 15000, 30000)
    for row in held_out_banners(rnd, evidence, observed, radius_ms=radius)
]
changes = list(state_changes(rnd))
```

The full alignment must pass its countdown guard. Each fold removes the
victims within the closed time window, including all their other deaths and
other matches sharing their native onset. The clock fit consumes kill times
and victim IDs only. A positive `error_ms` means the first visible banner
appeared later than predicted, after accounting for the frozen policy's
latency. Report every radius separately, including missing targets, failed
fits, prefix and suffix extrapolation. A small error on supported folds says
nothing about the missing ones or the absolute timing of player positions.

A change from dead to alive without a kill during that dead interval remains
an unconfirmed flag change. Verify ability use, subsequent raw snapshots and
native HUD imagery separately. A cast timestamp alone cannot establish when
a revival finished.

## Direct HUD evidence and static map consistency

```python
from experiments.trajectory_corridor.perception_hud import (
    checked_source, native_hud_samples,
)
from experiments.trajectory_corridor.perception_registration import outline_displacements
from src.vod_enrichment.smoke_layout import template

source, _ = checked_source(raw, config_path)
reg = source["registration"]
x, y, w, h = reg["rect"]
mask = template(source["map_name"], reg, repo_root)["mask"]
samples = []
for reading, image in native_hud_samples(raw, config_path):
    roi = image[y:y+h, x:x+w]
    samples.append((reading, outline_displacements(roi, mask)))
```

Use the exact bytes of `config.json` from the capture's
`native-evidence/measurements.zip` for `config_path`. The digest is specific
to this capture. Reformatting JSON or supplying the parent multi-map
configuration changes the digest.

Supply the repository root containing the registered minimap PNG as a
`Path`. Consume the entire iterator to verify every native presentation
timestamp. `media_path` can point to a relocated byte-identical video.
The reader supports the named health-bar capture with the name-over-HP
layout. `names_match` checks reproducibility of template matches. The
reader only asserts positive life evidence. A grey card, a missing name and
an unreadable bar never become an automatic death label. Evaluate fused
death labels from the original export in a separate column.

The registration check searches for a translation of the projected map's
thin white outlines within eight native pixels by default. It keeps a
global result and four quadrant results. The peak must be internal, have a
normalized correlation of at least 0.18 and beat non-neighbouring peaks by
at least 0.055. These limits define a diagnostic subset. Keep the rejected
frames and report support. Positive offsets point right and down. Compare
within-round drift separately from each round's median offset. Agreement
with the same map artwork cannot certify independent landmark accuracy.
Use only real, decoded frame times and unmodified snapshot coordinates for
any separate player-projection measurement.

## Multi-resolution preflight

`perception_hud_timing` accepts original 1280×720, 1920×1080 and 2560×1440
broadcasts. Pass an unpadded 8-bit luma plane to `timer_crop`, use a
separately trained digit atlas, and give all native readings (including
missing values) to `countdown_candidates`. Keep failed candidates. Verify
the round number, score and ten ordered player names independently before
accepting a fit. Each rendition needs its own clock. A fixed PTS difference
learned on another video is unsafe.

The standard international HUD uses the existing 1080p name and card
geometry after normalization. Only the HUD reader normalizes the image.
Fit registration to native artwork and use `independent_outline` on other
native frames. `independent_summary` rejects repeated or template timestamps.
Report every attempted check and the residuals on supported frames.

## Direct card and event diagnostics

`perception_hud_events` targets the compact name-over-HP layout with name
rows at y=585+100i in 1080p coordinates. Supply the frozen named-slot
verification, positive full-bar cue and an eye template from an independent
training frame. Short bar evidence requires an anchored run, contrast, HP
digits and upper statistics. A grey portrait needs the lower statistics and
credit glyphs to support death. `spectator` returns a slot only for a
distinct observer-eye match. Check it against the lower first-person HUD
independently because player camera captions can lag.

For standard international cards, `perception_hud_stats` checks the
replacement K/D/A line when the HP evidence is missing. Evaluate each
layout separately. The two card readers do not modify production life
states, identity bindings or trajectory rules.

Run `life_changes` separately for each player and round with strictly
increasing native timestamps. Mark non-live or unverified frames invalid.
The detector reports the first of two consistent observations and the
later confirmation. Its return candidate is a change in visual evidence,
not proof of a particular ability use. Preserve abstentions and compare
predictions to independently projected events only after freezing them.
