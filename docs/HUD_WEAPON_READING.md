# HUD displayed weapon candidates

## Gray-path validation (2026-11-09)

`hud_weapon_pair_validation` evaluates the gray primitive in unconditional shadow
mode on exact human-referenced held-out-source crops. It checks training-source
separation, verifies crop hashes, reports actual production trigger counts, and
keeps shadow results separate from production behavior. It changes no policy.
The existing 30 confirmed calibration examples score 30/30 in shadow mode,
including 18 Classic/Bandit and 12 Sheriff/Ghost distractors; actual production
gray calls on these examples are zero. Blank/dead/unsupported-layout checks are
synthetic guard checks, not real unreadable-region visual acceptance.

An additional 140 native slot observations on unused Haven/Lotus/Split frames
find two naturally triggered pair checks in Split. These have a separate two-card
assisted review page and no human labels yet, so no natural-trigger accuracy is
reported. The frames are new, but their match series were previously exposed.
They cannot restore an untouched-source independent-test claim.

## Human broadcast template bank (2026-11-09)

The 26 training-source proposals are now human-confirmed: Classic 10, Bandit 3
and Sheriff 13. `hud_weapon_template_bank` builds an optional assets manifest
from applicable verified human-video references and native crops. It rejects
calibration/test sources, unverified suggestions and skill weapon classes.
WeaponReader verifies reference and pixel hashes and the human label/source
again when loading a bank. The assets manifest preserves all official templates
and adds these broadcast features for the conditional gray verifier only.

Use `FullReader(..., weapon_assets=<human-bank/assets.json>)` or pass the same
manifest to `hud_weapons_run --assets`. Confirmed calibration examples never
become training templates. Native orientation is canonicalized internally;
source evidence remains unchanged. The loaded bank is identified by its assets
hash and `human_broadcast_templates` count in reading provenance.

The separate new calibration import contains 30 confirmed examples (Classic 14,
Bandit 4, Sheriff 6, Ghost 6), all correct before/after bank integration. These
examples follow the already decisive shape path, so they are regression evidence,
not a direct new-source test of the gray verifier. Old feedback stays 146/146;
its two ambiguous cases use the new templates but were previously exposed.
Independent acceptance remains open.

## Classic/Bandit local gray candidate v4 (2026-11-09)

The reader now has a conditional gray verifier for ambiguous Classic/Bandit
shape matches. It runs only when those classes are the shape top two, the
leading shape has the existing minimum score, and every outside class is below
it by the existing margin. Each official sidearm alpha is rendered at 25
subpixel phases; global, barrel and grip grayscale correlations are compared.
The global gray winner must agree with the original shape winner, and the pair
gray difference must reach the existing 0.06 margin. Other sidearms can veto
the verifier. This adds a separate candidate evidence path; it is not an
independently calibrated probability or a class-specific lowering of the old
shape margin.

The previous two Classic unknowns become correct outputs on the already reviewed
feedback, reaching 146/146 while the original 20 calibration points remain
20/20. Existing seven Bandit reference outputs and all other weapon values stay
unchanged. No fresh acceptance claim follows from this same-material check.

Additional material is prepared separately: 26 deduplicated training-source
native cards for proposed real-broadcast templates, and 30 new calibration
cards selected from six additionally acquired frames. Both are prediction-filled
human review. Candidate class assignments are not human labels. Proposed real
broadcast templates are not loaded by the reader before explicit confirmation;
v4 currently uses official icon raster variants only. Calibration/test samples
are not turned into training templates.

## Detached-fragment repair v3 (2026-11-09)

`hud-weapon-native-raster-3` retains nearby lateral fragments such as a detached
stock. A fragment must meet minimum size, horizontal distance and vertical overlap
conditions relative to the original largest component. Selection is symmetric
between sides, does not chain through other fragments and adds no artificial
bridge pixels. The native crop remains unchanged; the raw reading records every
component's geometry and whether it was retained. Lower currency glyphs remain
excluded by the geometric conditions. Score/margin and rasterization thresholds
are unchanged from v2, and there are no class/source-specific exceptions.

Four previously unknown Spectre references now produce Spectre. All other weapon
values remain unchanged on the replayed material: calibration stays 20/20, and
the other reviewed source improves from 140/146 to 144/146 correct outputs with
no incorrect emitted values. Two Classic samples remain unknown. These are
same-material development comparisons following inspection of the errors; no
fresh independent acceptance or unreadable-region safety claim follows.

## Native raster reader v2 (2026-11-08)

The active weapon candidate now uses `hud-weapon-native-raster-2`. The original
17-pixel-high `weapon` evidence remains available; a separate `weapon_icon` ROI
extends five pixels upward and has height 32, retaining magazines and stocks.
Both FullReader and frozen-output replay use this actual reader ROI. The
structured weapon field points to the expanded native evidence for v2 results.

Rather than enlarging the small broadcast bitmap for template comparison, v2
rasterizes each trimmed alpha template at the observed bitmap dimensions and
scores overlap with an aspect-ratio penalty. `hud_weapon_reader_policy.json`
pins the settings. Template alpha thresholds 127/160/180/200 were compared only
against 20 calibration references; 200 was selected. The existing minimum score
and margin were retained. No neural model was trained and no source-specific
exceptions were added.

Calibration improves from 12/20 correct outputs to 20/20. A frozen follow-up on
the previously reviewed other match improves 115/146 correct outputs to 140/146,
with all 140 outputs correct and six Classic/Spectre samples remaining unknown.
The previously exposed other-match errors prevent a new independent acceptance
claim. No unreadable-reference safety result or all-class acceptance is claimed.

`hud_weapon_evaluate` compares frozen predictions and records explicit crop
rebinding at unchanged source/PTS/slot. It validates the original reference crop,
the source-frame digest and the replacement crop's exact native pixels before
changing an evaluation-side crop reference. Original human values and files are
preserved. All non-weapon values are asserted unchanged by `hud_weapons_run`.

The weapon field reads the ordinary weapon icon displayed in a side card. It
does not establish the currently held item or the full primary/secondary loadout.
Chamber Headhunter and Tour de Force belong to the ability resource subsystem;
they are excluded from both the classifier's ordinary classes and reference
imports. No aliases map those abilities to Sheriff or Operator.

## Fixed vocabulary

| Group | Stable IDs |
|---|---|
| Sidearms | classic, shorty, frenzy, ghost, sheriff, bandit |
| SMGs | stinger, spectre |
| Shotguns | bucky, judge |
| Rifles | bulldog, guardian, phantom, vandal, warden |
| Snipers | marshal, outlaw, operator |
| Heavy | ares, odin |
| Melee | melee |

The 20 ordinary firearms plus melee are pinned in `hud_weapon_classes.json`.
Names come from the official arsenal and the Warden 13.06 release notes:
https://playvalorant.com/en-us/arsenal/
https://playvalorant.com/en-gb/news/game-updates/valorant-patch-notes-13-06/
Warden was introduced on 2026-09-22. A matching shape in earlier footage, or
without a supplied match date, remains unknown instead of falling back to a
different gun. A later date alone does not prove tournament patch availability.
The RIB internal alias `bandit = Classic` is not applied to this visual vocabulary.

Unknown/unreadable, icon not displayed, unsupported layout and version conflicts
are states/reasons, not extra ordinary weapon classes. A blank crop is never a
zero, melee, or proof that the player has no gun. Missing identity/life does not
clear a valid weapon candidate. Active dead-card geometry is not supported.

## Reader and evidence

`FullReader(..., weapon_assets=<assets.json>, match_date='YYYY-MM-DD')` enables
the candidate. It reuses the configured active/preround weapon ROIs. Native
evidence stays upright and unmodified; a derived binary shape is mirrored on the
left for comparison with the exported game icons. Shape scores, candidate ranks,
source template hashes and class-config hashes accompany `HudInformation.weapon`.
`weapon_display_state` is separate. Both fields remain candidates.

The initial assets are public game-icon exports from valorant-api.com. They are
downloaded locally outside Git with their URLs and SHA-256 digests; broadcast and
historical-patch compatibility is unvalidated. No cropped model suggestion or RIB
value becomes a human weapon reference. The initial IoU/margin settings are fixed
development heuristics, not calibrated confidence or acceptance thresholds.

`python -m src.vod_enrichment.hud_weapons_run --predictions <assisted predictions>
--assets <assets.json> --output <new-directory>` adds weapon observations to
frozen HUD readings and asserts that existing resource values stay unchanged.
It saves all ten slots including unsupported observations, then prepares at most
30 native cards per review page. Cards lacking usable crop geometry are counted
in structured results but omitted from the review queue. The shared review view
provides the fixed class dropdown, native crop, source frame, unknown/absence
actions and explicit human confirmation. Existing resource review packets and
their human annotations are not overwritten.

Weapon exports use the existing review format and can be imported via
`hud_resource_blind import-reviews` in its authorized assisted mode. Explicit
weapon labels are checked against the fixed vocabulary; skill weapon names are
rejected. Source allocation and prediction exposure provenance remain intact.

Initial outputs contain 190 slot observations across the new calibration/test
sources, and 180 reviewable cards. No weapon human references exist yet; class
coverage, precision and readability coverage must be measured after review.
