# RIB replay data format

This describes the rib.gg 2D replay download format, not official Riot statistics or full 3D demos. Coverage figures below are dated historical inventory.

## Layout

Root of the 2026 dump: `exports/vct_2026/`.

```
exports/vct_2026/
  events.json                 # event list + coverage
  catalog.jsonl               # one JSON object per map
  run_summary.json            # harvest status / missing series
  VCT_2026_<Region>_Stage_N/          # VCT
  Challengers_2026_<Region>_.../      # VCL, names follow VLR.gg
  VCL_26_<Event>/                     # VCL events VLR itself titles this way
    <Stage>/
      <seriesId>_<TeamA>_vs_<TeamB>/
        match.json            # series sidecar
        m1_<map>.json         # map 1 replay
        m2_<map>.json
```

- Folder number is rib.gg **series id** (`match_id` / `series_id`).
- `mN_<map>.json` is map number N of that series. `map_id` is `{seriesId}-m{N}` (example: `360-m1`).
- `teams[0]` in `match.json` is replay team **A**; `teams[1]` is team **B**.
- Ignore `exports/vct_2026/details/` (early flat copies of a couple of maps). Prefer the event/stage/match tree.
- Use `src/refresh_vct_2026.py` for direct refreshes, or `src/vct_browser_job.js` with `src/vct_harvest_bundle.py` / `src/vct_save_server.py` for browser harvesting. The obsolete `be-prod.rib.gg` bulk downloader and flat-directory receiver have been removed.

Replay files come from:

```
GET https://rib.gg/api/matches/{seriesId}/replay-data?mapId={seriesId}-m{N}
```

## Coverage (as of 2026-08-19)

On disk: **547 VCT maps** (~220 series) plus **510 Challengers maps** (201 series).

### VCT 2026

| Event folder | Stages on disk | Series folders | Maps |
|---|---|---|---|
| `VCT_2026_Americas_Stage_1` | Group Stage, Playoffs | 42 | 105 |
| `VCT_2026_Americas_Stage_2` | Group Stage | 28 | 66 |
| `VCT_2026_EMEA_Stage_1` | Group Stage, Playoffs | 30 | 79 |
| `VCT_2026_EMEA_Stage_2` | Play-Ins, Group Stage | 41 | 99 |
| `VCT_2026_Pacific_Stage_2` | Play-Ins, Group Stage | 32 | 81 |
| `VCT_2026_China_Stage_2` | Play-Ins, Seed Deciders, Group Stage | 47 | 117 |
| `Valorant_Champions_2026` | — | 0 | 0 |

**Not on rib.gg, so not here:** Kickoff (all regions), Masters, Pacific Stage 1, China Stage 1. Champions had no completed matches at harvest time.

**Completed on rib.gg but replay-data 404 (no map JSON):** see `run_summary.json` → `no_replay_completed_series` (20 VCT series). China Stage 2 examples: 373, 375, 377, 381, 382.

### Challengers League 2026

Event folder names follow **VLR.gg**, not rib.gg nicknames. Catalog/API `tier` is `VCL`; `circuit` is `Valorant Challengers League 2026`.

| Event folder (VLR name) | Stages on disk | Series | Maps |
|---|---|---|---|
| `Challengers_2026_LATAM_South_ACE_Stage_2` | Playoffs | 6 | 17 |
| `Challengers_2026_Brazil_Gamers_Club_Stage_2` | Regular Phase, Play In, Playoffs, Relegation | 58 | 137 |
| `Challengers_2026_EMEA_Stage_3` | Group Stage, Playoffs | 34 | 90 |
| `Challengers_2026_EMEA_Last_Chance_Qualifier` | Group Stage, Playoffs | 23 | 58 |
| `Challengers_2026_North_America_ACE_Stage_3` | Swiss Stage, Playoffs | 60 | 148 |
| `Challengers_2026_LATAM_North_ACE_Stage_2` | Playoffs | 6 | 21 |
| `Challengers_2026_Korea_WDG_Split_2` | Playoffs | 5 | 13 |
| `Challengers_2026_Japan_Season_Finals` | Preliminary Round, Main Event | 5 | 15 |
| `VCL_26_Americas_Last_Chance_Qualifier` | Group Stage | 3 | 7 |
| `VCL_26_Latin_America_Finals` | Main Event | 1 | 4 |

Korea on rib.gg is playoffs only (VLR also has group matches). Game Changers and Esports World Cup have no replay-data.

**Challengers completed on rib.gg but replay-data 404:** Brazil Play In 7/12/21, Brazil Relegation 448/449/498/499/500, EMEA LCQ Group 306/308/310/312, Americas LCQ Grand Final 561.

Map pool observed: `ascent`, `bind`, `breeze`, `fracture`, `haven`, `lotus`, `pearl`, `split`, `summit`, `sunset`.

Known nits: `Play-Ins/752_Trace_Esports_vs_JD_Gaming` has the two map files but no `match.json`. `catalog.jsonl` may contain historical duplicate lines; loaders keep the last `map_id`.

## Index files

### `events.json`

Harvest inventory: year, circuit, source URL, events with `event_id`, `event_name`, `slug`, `stages`, `completed_matches`, `other_matches`. Also lists names missing on rib.gg.

### `catalog.jsonl`

One object per downloaded map. Typical fields:

| Field | Meaning |
|---|---|
| `event_id`, `event_name` | event as named on VLR.gg |
| `circuit`, `tier`, `vlr_url` | `Valorant Champions Tour 2026` / `VCT`, or `Valorant Challengers League 2026` / `VCL` |
| `stage` | e.g. `Group Stage`, `Playoffs`, `Play-Ins: Lower Final` |
| `series_id` | series / BO match id |
| `match_name`, `teams`, `start_date` | series metadata |
| `map_number`, `map_id`, `map_name` | which map of the series |
| `rounds` | round count on that map |
| `completed`, `download_status` | should be `true` / `downloaded` |
| `source_url`, `api_url` | rib.gg page and replay-data URL |
| `details_file`, `rel_path` | path under the repo / under `exports/vct_2026/` |

`match_id` and `parent_event_name` are only present on a couple of early rows; use `series_id` + `map_id`.

### `match.json` (per series folder)

```json
{
  "event_id": 104,
  "event_name": "VCT 2026: China Stage 2",
  "stage": "Group Stage",
  "match_id": 360,
  "match_name": "Wolves Esports vs Titan Esports Club",
  "teams": ["Wolves Esports", "Titan Esports Club"],
  "start_date": "2026-07-09",
  "source_url": "https://rib.gg/matches/360",
  "maps": [
    {
      "map_id": "360-m1",
      "map_name": "sunset",
      "rounds": 18,
      "rel_path": "VCT_2026_China_Stage_2/Group_Stage/360_Wolves_Esports_vs_Titan_Esports_Club/m1_sunset.json"
    }
  ]
}
```

`rel_path` is relative to `exports/vct_2026/`.

## Map replay JSON

Each `mN_*.json` is a single object:

```json
{ "replayData": { "map", "agents", "bounds", "roster", "rounds" } }
```

Files are several MB. Do not pretty-print or rewrite them unless asked.

### `replayData.map`

String map name, e.g. `"sunset"`.

### `replayData.bounds`

2D minimap AABB. No Z.

```json
{ "min": { "x": -6000, "y": -5800 }, "max": { "x": 6450, "y": 6000 } }
```

Coordinates are planar (rib.gg minimap space), not full 3D world space.

### `replayData.roster`

`playerId → { "name", "team" }`. Ten players. `team` is only `"A"` or `"B"`. Player ids are stable rib.gg numeric ids stored as strings (`"732"`).

### `replayData.agents`

`playerId → agentInternalName` for the **whole map** (locked agents, not per-round). Examples: `viper`, `omen`, `sage`, `cypher`, `sova`, `neon`.

### `replayData.rounds`

Array, one object per round:

| Field | Type | Meaning |
|---|---|---|
| `roundNum` | int | 1-based round number |
| `winner` | `"A"` \| `"B"` | round winner |
| `winType` | string | `opponentEliminated`, `bombDefused`, `bombExploded` |
| `attackerTeam` | `"A"` \| `"B"` | attack side this round (side swap at round 13) |
| `durationMs` | number | round length in ms, including buy/freeze |
| `freezetimeEndT` | number | timestamp when action phase starts (~28500 on a normal round; much larger if paused) |
| `playerStats` | — | **not present** |
| `playerStates` | object | per-player state timeline |
| `events` | array | discrete replay events |

Time `t` is **milliseconds from the start of that round**. Action-phase `snapshot` events are ~**1000 ms** apart per player.

Round 1 can have a huge `durationMs` / `freezetimeEndT` when the broadcast clock includes a long pre-game or tech pause.

### `playerStates`

`playerId → [ { t, alive, armor, money, health, maxHealth, weapon, loadoutValue, abilities? }, ... ]`

Recorded on state changes, not every frame.

- `weapon`: internal gun name (`vandal`, `phantom`, `operator`, `bandit` = Classic, `sheriff`, `ghost`, `spectre`, …). `"spike"` means the player is holding the spike. `null` means no gun in hand.
- `abilities`: `{ "id": "poison-cloud", "charges": 0 }[]`. Charge counts, not cooldown remaining.
- `loadoutValue`: current loadout credit value.
- `money` / `armor` / `health`: current values at `t`.

Use this for economy, armor, spike carrier, alive/dead, and remaining ability charges.

### `events`

Seven `type` values:

| `type` | Extra fields | Meaning |
|---|---|---|
| `snapshot` | `actorId`, `pos{x,y}`, `viewVector{x,y}` | position + facing (~1 Hz) |
| `ability` | `actorId`, `pos`, `ability` | ability **cast** (internal name, e.g. `dark-cover`, `recon-bolt`) |
| `damage` | `actorId`, `targetId`, `pos` | a hit occurred; **no damage amount, no HS, no weapon** |
| `kill` | `actorId`, `targetId`, `pos`, `targetPos`, `weapon?` | kill; `weapon` may be `null` for ability kills |
| `plant` | `actorId`, `pos` | spike plant |
| `defuse` | `actorId`, `pos` | spike defuse |
| `explode` | `actorId`, `pos` | spike exploded |

Shared on every event: `t`, `pos`, `type`. Vast majority of rows are `snapshot`.

Ability events are cast location only. There is no smoke-wall geometry, dart path, or drone route.

## What you can and cannot derive

**Can:** series results, map scores, attack/defense, round win method, locked agents, K/D and kill sites, weapon kill mix, plant/defuse sites, movement heatmaps (2D, ~1 s), ability-cast counts/locations, economy and loadout timelines, spike holder.

**Cannot (not in the JSON):** 3D height, per-shot accuracy, damage dealt / ADR / HS%, missed shots, ACS / KAST as official fields (recompute from events if needed), full ability geometry, coach/timeout reason, map veto order, Kickoff/Masters/missing Stage 1/Champions.

Club names live in `match.json` / `catalog.jsonl`, not inside `replayData`. Join on player id for names/agents, and on series folder / `teams` for org names.

