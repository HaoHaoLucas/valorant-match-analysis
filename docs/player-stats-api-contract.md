# Player statistics API contract

VLR player IDs remain separate from RIB player IDs. All routes below use VLR SQLite data and return `source: "vlr.gg"`.

Shared optional filters: `event_id` (integer), `date_from`, `date_to` (inclusive `YYYY-MM-DD`), `team` (exact team tag), `agent` (exact lowercase agent name). Invalid dates/ranges return 422. Percent values are 0–100. Nullable statistics remain `null`; ACS, ADR and KAST are weighted by the rounds of maps where that statistic exists. `hs` is explicitly an average of available per-map percentages, since shot denominators are unavailable.

```ts
type Summary = {
  maps: number; matches: number; rounds: number;
  kills: number|null; deaths: number|null; assists: number|null;
  kd: number|null; acs: number|null; adr: number|null;
  kast: number|null; hs: number|null;
  fk: number|null; fd: number|null;
  first_date: string|null; last_date: string|null;
};
type PlayerRow = Summary & {
  player_id: number; player_name: string; team: string;
  teams: string[]; agents: string[];
};
type AgentRow = Summary & { agent: string; players: number };
type RecentMatch = Summary & {
  vlr_match_id: number; event_id: number; event_name: string;
  stage: string|null; played_at: string|null;
  team_a: string; team_b: string; score_a: number|null; score_b: number|null;
  source_url: string; team: string; agents: string[];
  map_results: {
    game_id: number; map_name: string|null; map_number: number;
    agent: string|null; score_a: number|null; score_b: number|null;
    kills: number|null; deaths: number|null; assists: number|null;
    acs: number|null; adr: number|null; kast: number|null;
  }[];
};
```

- `GET /api/vlr/player-filters` (no parameters): `{ source, events: {event_id,name,maps,matches,first_date,last_date}[], teams: string[], agents: string[], date_min: string|null, date_max: string|null, players: number, maps: number, matches: number }`. Only maps with player statistics contribute coverage.
- `GET /api/vlr/player-directory`: shared filters plus `q` (name/id search), `min_maps` (default 1), `sort` (`acs`, `adr`, `kd`, `kast`, `maps`, `name`, `recent`; default `acs`), `page` (1-based; default 1), `page_size` (1–100; default 30). Response `{source, players: PlayerRow[], total, page, page_size, total_pages, summary: Summary}`. Summary covers the shared filters before search/min_maps; its maps/rounds count each actual map/round once.
- `GET /api/vlr/players/{player_id}/profile`: shared filters plus `recent_limit` (1–30, default 10), `recent_offset` (default 0). Response `{source, player: {player_id,player_name,team,teams:string[]}, summary: Summary, agents: AgentRow[], recent_matches: RecentMatch[], recent_total: number, recent_limit: number, recent_offset: number, events: {event_id,name,maps,matches}[]}`. Existing player with no matching sample returns 200 with empty data; unknown ID returns 404. Identity uses their latest known appearance; all statistical sections use the shared filters.
- `GET /api/vlr/agents`: shared filters. Response `{source, agents: AgentRow[]}`. Here maps/rounds refer to player-map/player-round samples; picks of the same agent by opponents count separately.

Existing `/api/vlr/players` and `/api/vlr/players/{player_id}` remain compatible.
