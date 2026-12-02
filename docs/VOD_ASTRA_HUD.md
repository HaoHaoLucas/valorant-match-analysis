# Astra Nebula broadcast HUD candidates

Run the standalone reader against a local 16:9 broadcast with the Americas 2026 active player cards. It uses the pinned Valoscribe portraits, layout gate and active health bars from `HudReader`. The only match input is the video. Choose the half-open source interval from the broadcast. Times on the command line are seconds.

```sh
python -m src.vod_enrichment.valoscribe_backend fetch
python -m src.vod_enrichment.astra_hud broadcast.mp4 output_directory --start 6100 --end 9000
```

Use a new output directory for each run. Use `--dependency` to supply the existing pinned Valoscribe checkout. The default cadence is 2 Hz. The coordinates were measured on proportionally normalized 1920×1080 player cards. The active layout gate checks all ten portraits. Readability requires the active bar and health glyphs on the specific Astra card. The smoke icon is the third glyph on the upper ability row on both sides. The generic resource slots cover shared stars on this layout. Their counts and the assisted full-map merge are outside this reader.

The reader samples the icon foreground and adjacent background, checks neighboring ability glyphs, and rejects a brightness drop shared by the card. It requires two agreeing observations on each side of an edge. Missing cards, unverified portraits, unreadable icons, large PTS gaps and detected scene cuts interrupt continuity. Cut detection is a coarse center-view color histogram heuristic. A missed cut or a false reset can affect a candidate. Repeated gray observations provide no new edge.

## Consumer contract

Read `candidates.json`. Match the source video (basename and size) and use `events[].video_interval_ms` in source PTS milliseconds to compare against independently timed smoke onsets. Each event includes `ability_id=nebula`, `agent=astra`, `screen_side`, zero-based `screen_slot`, `before`, `after` and `source=video_hud`. The three `evidence_frames` give the last bright, first dim and confirming dim card crops relative to this JSON. Inspect the card name in these frames when a player binding is needed. A slot applies to this broadcast interval only.

An edge supports a possible smoke use. Its observable meaning is a transition to the dim availability icon. The number of casts inside a gray interval is unknown. Effect onset, position, duration and confidence require other evidence. Retain unknown attribution if multiple players or bodies fit, if the observer feed could be a replay, if clocks or identities cannot be reconciled, or if the other Astra card is unreadable and might also explain the body. A nearby unique timestamp alone does not prove ownership.

`observations.json` records frame PTS, candidate Astra slots, card/ROI readings and scene cuts. Missing slots, null states and all observations on a flagged cut are unknown for event generation. The absence of an event cannot exclude a smoke.

