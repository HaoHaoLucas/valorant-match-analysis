"""BeautifulSoup parsers for vlr.gg overview / performance / economy tabs."""

from __future__ import annotations

import re
from typing import Any

from bs4 import BeautifulSoup, Tag

SIDE_MAP = {"mod-both": "both", "mod-t": "atk", "mod-ct": "def"}
MATRIX_KIND = {
    "mod-normal": "all",
    "mod-fkfd": "first",
    "mod-op": "op",
}
# Overview cell data-col aliases (live page uses fb/hsp; fixtures may use fk/hs)
OVERVIEW_COL_ALIAS = {
    "fb": "fk",
    "fk": "fk",
    "hsp": "hs",
    "hs": "hs",
    "acs": "acs",
    "adr": "adr",
    "kast": "kast",
    "kd-diff": "kd_diff",
    "kills": "kills",
    "deaths": "deaths",
    "assists": "assists",
    "fd": "fd",
}
PERF_HEADERS = {
    "2K": "stat_2k",
    "3K": "stat_3k",
    "4K": "stat_4k",
    "5K": "stat_5k",
    "1v1": "clutch_1v1",
    "1v2": "clutch_1v2",
    "1v3": "clutch_1v3",
    "1v4": "clutch_1v4",
    "1v5": "clutch_1v5",
    "ECON": "econ",
    "PL": "plants",
    "DE": "defuses",
}
BUY_LABELS = {"": "eco", "$": "$", "$$": "$$", "$$$": "$$$"}

_PLAYER_HREF = re.compile(r"/player/(\d+)/")
_MATCH_HREF = re.compile(r"^/(\d+)/")
_EVENT_HREF = re.compile(r"/event/(\d+)/([^/?#]+)")
_INT = re.compile(r"^[+-]?\d+$")
_FLOAT = re.compile(r"^[+-]?\d+(?:\.\d+)?$")
_COUNT_WON = re.compile(r"(\d+)\s*\(\s*(\d+)\s*\)")
_LEADING_INT = re.compile(r"^\s*(\d+)")


def _soup(html: str) -> BeautifulSoup:
    return BeautifulSoup(html, "html.parser")


def _clean(text: str | None) -> str:
    if not text:
        return ""
    return re.sub(r"\s+", " ", text).strip()


def _parse_number(text: str | None) -> int | float | None:
    if text is None:
        return None
    t = _clean(text).replace(",", "")
    if not t or t in {",", "/", "-", "–"}:
        return None
    t = t.replace("%", "")
    if _INT.fullmatch(t):
        return int(t)
    if _FLOAT.fullmatch(t):
        return float(t)
    return None


def _parse_bank(text: str | None) -> int | None:
    """Convert '0.3k' / '6.3k' / '3750' to credits."""
    if text is None:
        return None
    t = _clean(text).lower().replace(",", "")
    if not t:
        return None
    if t.endswith("k"):
        try:
            return int(round(float(t[:-1]) * 1000))
        except ValueError:
            return None
    return _parse_number(t) if isinstance(_parse_number(t), (int, float)) else None


def _side_values(cell: Tag) -> dict[str, int | float | None]:
    out: dict[str, int | float | None] = {"both": None, "atk": None, "def": None}
    for span in cell.select("span.side"):
        classes = span.get("class") or []
        for cls, key in SIDE_MAP.items():
            if cls in classes:
                out[key] = _parse_number(span.get_text())
                break
    # Fallback: plain text single value → both
    if out["both"] is None and out["atk"] is None and out["def"] is None:
        out["both"] = _parse_number(cell.get_text())
    return out


def _map_unavailable(game: Tag) -> bool:
    text = game.get_text(" ", strip=True)
    return (
        "Not played" in text
        or "Stats from this map are not available yet" in text
        or "Stats from this map are not available" in text
    )


def _map_name_from_game(game: Tag) -> str | None:
    el = game.select_one(".map")
    if not el:
        return None
    raw = _clean(el.get_text(" ", strip=True))
    # e.g. "Breeze PICK 53:51" or "Haven"
    raw = re.sub(r"\b(PICK|BAN)\b.*$", "", raw, flags=re.I).strip()
    raw = re.sub(r"\d+:\d+\s*$", "", raw).strip()
    return raw or None


def _map_scores(game: Tag) -> tuple[int | None, int | None]:
    scores = [_parse_number(s.get_text()) for s in game.select(".score")]
    scores = [int(s) for s in scores if isinstance(s, (int, float))]
    if len(scores) >= 2:
        return scores[0], scores[1]
    return None, None


def _player_id_from_href(href: str | None) -> int | None:
    if not href:
        return None
    m = _PLAYER_HREF.search(href)
    return int(m.group(1)) if m else None


def _empty_player_stats(game_id: int, player_id: int, name: str, team: str, agent: str | None) -> dict[str, Any]:
    row: dict[str, Any] = {
        "game_id": game_id,
        "player_id": player_id,
        "player_name": name,
        "team": team,
        "agent": agent,
    }
    for metric in (
        "kills",
        "deaths",
        "assists",
        "kd_diff",
        "acs",
        "kast",
        "adr",
        "hs",
        "fk",
        "fd",
    ):
        for side in ("both", "atk", "def"):
            row[f"{metric}_{side}"] = None
    for key in (
        "stat_2k",
        "stat_3k",
        "stat_4k",
        "stat_5k",
        "clutch_1v1",
        "clutch_1v2",
        "clutch_1v3",
        "clutch_1v4",
        "clutch_1v5",
        "econ",
        "plants",
        "defuses",
    ):
        row[key] = None
    return row


def _apply_sides(row: dict[str, Any], metric: str, sides: dict[str, int | float | None]) -> None:
    for side, val in sides.items():
        row[f"{metric}_{side}"] = val


def _parse_overview_row(row: Tag, game_id: int) -> dict[str, Any] | None:
    """Parse modern ovw-row or classic table tr."""
    link = row.select_one('a[href*="/player/"]')
    if not link:
        return None
    player_id = _player_id_from_href(link.get("href"))
    if player_id is None:
        return None

    name_el = link.select_one(".ovw-player-name") or link
    name = _clean(name_el.get_text())
    tag_el = row.select_one(".ovw-player-tag") or row.select_one(".mod-team")
    team = _clean(tag_el.get_text()) if tag_el else ""
    agent_img = row.select_one(".ovw-agents img[title], .ovw-agents img[alt], img[title], img[alt]")
    agent = None
    if agent_img:
        agent = agent_img.get("title") or agent_img.get("alt")
        if agent:
            agent = agent.strip().lower()

    stats = _empty_player_stats(game_id, player_id, name, team, agent)

    # Classic td[data-col] layout (fixtures / older markup)
    for td in row.select("td[data-col]"):
        col = td.get("data-col") or ""
        if col == "rating2" or col.startswith("rating"):
            continue
        metric = OVERVIEW_COL_ALIAS.get(col)
        if not metric:
            continue
        _apply_sides(stats, metric, _side_values(td))

    # Modern ovw-cell layout
    for cell in row.select("div.ovw-cell[data-col]"):
        col = cell.get("data-col") or ""
        if col == "rating2" or col.startswith("rating"):
            continue
        metric = OVERVIEW_COL_ALIAS.get(col)
        if not metric:
            continue
        _apply_sides(stats, metric, _side_values(cell))

    for kda in row.select("span.ovw-kda-stat[data-col], .ovw-kda-stat[data-col]"):
        col = kda.get("data-col") or ""
        metric = OVERVIEW_COL_ALIAS.get(col)
        if metric:
            _apply_sides(stats, metric, _side_values(kda))

    return stats


def parse_overview(html: str) -> dict[str, Any]:
    soup = _soup(html)

    team_links = soup.select(".match-header-link .wf-title-med, a.match-header-link")
    teams = [_clean(t.get_text()) for t in soup.select(".wf-title-med")]
    if len(teams) < 2:
        teams = [_clean(t.get_text()) for t in soup.select("a.match-header-link")]
    team_a = teams[0] if teams else ""
    team_b = teams[1] if len(teams) > 1 else ""

    score_a = score_b = None
    score_root = soup.select_one(".match-header-vs-score")
    if score_root:
        nums = [
            _parse_number(s.get_text())
            for s in score_root.select(
                ".match-header-vs-score-winner, .match-header-vs-score-loser, span"
            )
        ]
        nums = [int(n) for n in nums if isinstance(n, (int, float))]
        # Prefer loser/winner spans in DOM order within first score block
        block = score_root.select_one(".sp-hide") or score_root
        spans = block.select(
            "span.match-header-vs-score-loser, span.match-header-vs-score-winner"
        )
        if len(spans) >= 2:
            score_a = int(_parse_number(spans[0].get_text()) or 0)
            score_b = int(_parse_number(spans[1].get_text()) or 0)
        elif len(nums) >= 2:
            score_a, score_b = nums[0], nums[1]

    event_a = soup.select_one("a.match-header-event")
    event_id = None
    event_name = None
    event_url = None
    stage = None
    if event_a:
        href = event_a.get("href") or ""
        m = _EVENT_HREF.search(href)
        if m:
            event_id = int(m.group(1))
            event_url = f"https://www.vlr.gg/event/{m.group(1)}/{m.group(2)}"
        title = event_a.select_one("div[style*='font-weight']") or event_a
        # Prefer nested title div
        for div in event_a.select("div"):
            style = div.get("style") or ""
            if "font-weight" in style:
                event_name = _clean(div.get_text())
                break
        if not event_name:
            event_name = _clean(event_a.get_text())
        series_el = event_a.select_one(".match-header-event-series")
        if series_el:
            stage = _clean(series_el.get_text())

    played_at = None
    patch = None
    date_el = soup.select_one(".match-header-date")
    if date_el:
        moment = date_el.select_one("[data-utc-ts]")
        if moment and moment.get("data-utc-ts"):
            played_at = moment["data-utc-ts"].replace(" ", "T")
        italic = date_el.select_one("div[style*='italic']")
        if italic:
            patch = _clean(italic.get_text())
            patch = re.sub(r"^Patch\s+", "", patch, flags=re.I)

    veto = None
    note = soup.select_one(".match-header-note")
    if note:
        veto = _clean(note.get_text(" ", strip=True))

    maps: list[dict[str, Any]] = []
    players: list[dict[str, Any]] = []
    map_number = 0
    for game in soup.select("div.vm-stats-game[data-game-id]"):
        gid_raw = game.get("data-game-id")
        if not gid_raw or gid_raw == "all":
            continue
        try:
            game_id = int(gid_raw)
        except ValueError:
            continue
        map_number += 1
        unavailable = _map_unavailable(game)
        sa, sb = _map_scores(game)
        map_row = {
            "game_id": game_id,
            "map_number": map_number,
            "map_name": _map_name_from_game(game),
            "score_a": sa,
            "score_b": sb,
            "stats_available": not unavailable,
        }
        maps.append(map_row)
        if unavailable:
            continue

        rows = game.select("div.ovw-row")
        if not rows:
            rows = game.select("tbody tr, tr")
        for row in rows:
            parsed = _parse_overview_row(row, game_id)
            if parsed:
                players.append(parsed)

    return {
        "team_a": team_a,
        "team_b": team_b,
        "score_a": score_a,
        "score_b": score_b,
        "event_id": event_id,
        "event_name": event_name,
        "event_url": event_url,
        "stage": stage,
        "played_at": played_at,
        "patch": patch,
        "veto": veto,
        "maps": maps,
        "player_map_stats": players,
    }


def _team_player_name(cell: Tag) -> str:
    # Prefer direct text node / first text in team div
    team_div = cell.select_one(".team")
    if not team_div:
        return _clean(cell.get_text())
    # clone-ish: get text without tag
    tag = team_div.select_one(".team-tag")
    name = _clean(team_div.get_text())
    if tag:
        tag_text = _clean(tag.get_text())
        if tag_text and name.endswith(tag_text):
            name = _clean(name[: -len(tag_text)])
    return name


def _leading_count(text: str) -> int | None:
    m = _LEADING_INT.match(_clean(text))
    return int(m.group(1)) if m else None


def parse_performance(
    html: str,
    name_to_id: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Parse performance tab. name_to_id maps player display name → id from overview."""
    soup = _soup(html)
    name_to_id = name_to_id or {}
    adv_by_game: dict[int, list[dict[str, Any]]] = {}
    matrices: list[dict[str, Any]] = []

    for game in soup.select("div.vm-stats-game[data-game-id]"):
        gid_raw = game.get("data-game-id")
        if not gid_raw or gid_raw == "all":
            continue
        try:
            game_id = int(gid_raw)
        except ValueError:
            continue
        if _map_unavailable(game):
            continue

        adv = game.select_one("table.mod-adv-stats")
        if adv:
            header_cells = adv.select("tr th")
            if not header_cells:
                # first row may be headers as td
                first = adv.select_one("tr")
                header_cells = first.select("th, td") if first else []
            headers = [_clean(h.get_text()) for h in header_cells]
            col_map: dict[int, str] = {}
            for i, h in enumerate(headers):
                key = PERF_HEADERS.get(h)
                if key:
                    col_map[i] = key

            for tr in adv.select("tr"):
                tds = tr.select("td")
                if len(tds) < 3:
                    continue
                pname = _team_player_name(tds[0])
                if not pname:
                    continue
                pid = name_to_id.get(pname)
                if pid is None:
                    # case-insensitive fallback
                    for k, v in name_to_id.items():
                        if k.lower() == pname.lower():
                            pid = v
                            break
                if pid is None:
                    continue
                entry: dict[str, Any] = {"game_id": game_id, "player_id": pid, "player_name": pname}
                for i, key in col_map.items():
                    if i >= len(tds):
                        continue
                    raw = _clean(tds[i].get_text(" ", strip=True))
                    if key.startswith("stat_") or key.startswith("clutch_"):
                        entry[key] = _leading_count(raw)
                    else:
                        entry[key] = _parse_number(raw)
                adv_by_game.setdefault(game_id, []).append(entry)

        for table in game.select("table.mod-matrix"):
            classes = table.get("class") or []
            kind = None
            for cls, k in MATRIX_KIND.items():
                if cls in classes:
                    kind = k
                    break
            if kind is None:
                # adjacent label fallback
                prev = table.find_previous(
                    string=lambda s: isinstance(s, str)
                    and any(x in s for x in ("All Kills", "First Kills", "Op Kills"))
                )
                if prev:
                    if "First" in prev:
                        kind = "first"
                    elif "Op" in prev:
                        kind = "op"
                    else:
                        kind = "all"
            if kind is None:
                continue

            rows = table.select("tr")
            if len(rows) < 2:
                continue
            header = rows[0]
            col_names: list[str | None] = []
            for td in header.select("td")[1:]:
                col_names.append(_team_player_name(td) or None)

            for tr in rows[1:]:
                tds = tr.select("td")
                if len(tds) < 2:
                    continue
                row_name = _team_player_name(tds[0])
                row_id = name_to_id.get(row_name)
                if row_id is None:
                    for k, v in name_to_id.items():
                        if k.lower() == row_name.lower():
                            row_id = v
                            break
                if row_id is None:
                    continue
                for j, td in enumerate(tds[1:]):
                    if j >= len(col_names) or not col_names[j]:
                        continue
                    col_name = col_names[j]
                    col_id = name_to_id.get(col_name or "")
                    if col_id is None and col_name:
                        for k, v in name_to_id.items():
                            if k.lower() == col_name.lower():
                                col_id = v
                                break
                    if col_id is None:
                        continue
                    sqs = td.select(".stats-sq")
                    # First number: row → col; second: col → row
                    if len(sqs) >= 1:
                        n1 = _parse_number(sqs[0].get_text())
                        if isinstance(n1, (int, float)) and int(n1) > 0:
                            matrices.append(
                                {
                                    "game_id": game_id,
                                    "kind": kind,
                                    "killer_id": row_id,
                                    "victim_id": col_id,
                                    "kills": int(n1),
                                }
                            )
                    if len(sqs) >= 2:
                        n2 = _parse_number(sqs[1].get_text())
                        if isinstance(n2, (int, float)) and int(n2) > 0:
                            matrices.append(
                                {
                                    "game_id": game_id,
                                    "kind": kind,
                                    "killer_id": col_id,
                                    "victim_id": row_id,
                                    "kills": int(n2),
                                }
                            )

    return {"adv_stats": adv_by_game, "kill_matrix": matrices}


def _parse_count_won(text: str) -> tuple[int | None, int | None]:
    t = _clean(text)
    m = _COUNT_WON.search(t)
    if m:
        return int(m.group(1)), int(m.group(2))
    n = _parse_number(t)
    if isinstance(n, (int, float)):
        return int(n), None
    return None, None


def _buy_type_from_sq(sq: Tag) -> str:
    text = _clean(sq.get_text())
    if text in BUY_LABELS:
        return BUY_LABELS[text]
    if not text:
        return "eco"
    return text


def _side_from_sq(sq: Tag) -> str | None:
    classes = sq.get("class") or []
    if "mod-t" in classes:
        return "atk"
    if "mod-ct" in classes:
        return "def"
    return None


def parse_economy(html: str) -> dict[str, Any]:
    soup = _soup(html)
    team_rows: list[dict[str, Any]] = []
    round_rows: list[dict[str, Any]] = []

    for game in soup.select("div.vm-stats-game[data-game-id]"):
        gid_raw = game.get("data-game-id")
        if not gid_raw or gid_raw == "all":
            continue
        try:
            game_id = int(gid_raw)
        except ValueError:
            continue
        if _map_unavailable(game):
            continue

        teams_order: list[str] = []
        for table in game.select("table.mod-econ"):
            # Summary table has Pistol Won header
            header_text = _clean(table.get_text(" ", strip=True))
            if "Pistol" in header_text and "Eco" in header_text:
                for tr in table.select("tr"):
                    tds = tr.select("td")
                    if len(tds) < 6:
                        continue
                    team = _clean(tds[0].get_text())
                    # strip img alt noise — team div text
                    team_el = tds[0].select_one(".team")
                    if team_el:
                        team = _clean(team_el.get_text())
                    if not team:
                        continue
                    teams_order.append(team)
                    pistol = _parse_number(tds[1].get_text())
                    eco_p, eco_w = _parse_count_won(tds[2].get_text())
                    s_eco_p, s_eco_w = _parse_count_won(tds[3].get_text())
                    s_buy_p, s_buy_w = _parse_count_won(tds[4].get_text())
                    full_p, full_w = _parse_count_won(tds[5].get_text())
                    team_rows.append(
                        {
                            "game_id": game_id,
                            "team": team,
                            "pistol_won": int(pistol) if isinstance(pistol, (int, float)) else None,
                            "eco_played": eco_p,
                            "eco_won": eco_w,
                            "semi_eco_played": s_eco_p,
                            "semi_eco_won": s_eco_w,
                            "semi_buy_played": s_buy_p,
                            "semi_buy_won": s_buy_w,
                            "full_buy_played": full_p,
                            "full_buy_won": full_w,
                        }
                    )
            elif "BANK" in header_text or table.select("div.round-num"):
                # Round economy table
                if not teams_order:
                    # read from first column labels
                    first_td = table.select_one("tr td")
                    if first_td:
                        for t in first_td.select(".team"):
                            teams_order.append(_clean(t.get_text()))
                if len(teams_order) < 2:
                    continue
                team_a, team_b = teams_order[0], teams_order[1]
                for td in table.select("tr td"):
                    rn_el = td.select_one("div.round-num")
                    if not rn_el:
                        continue
                    rn = _parse_number(rn_el.get_text())
                    if not isinstance(rn, (int, float)):
                        continue
                    round_num = int(rn)
                    banks = td.select("div.bank")
                    sqs = td.select("div.rnd-sq")
                    if len(sqs) < 2:
                        continue
                    bank_a = _parse_bank(banks[0].get_text()) if len(banks) >= 1 else None
                    bank_b = _parse_bank(banks[1].get_text()) if len(banks) >= 2 else None
                    for team, sq, bank in (
                        (team_a, sqs[0], bank_a),
                        (team_b, sqs[1], bank_b),
                    ):
                        classes = sq.get("class") or []
                        won = 1 if "mod-win" in classes else 0
                        title = sq.get("title")
                        loadout = None
                        if title is not None and str(title).strip() != "":
                            try:
                                loadout = int(float(str(title).strip()))
                            except ValueError:
                                loadout = _parse_number(str(title))
                                if isinstance(loadout, float):
                                    loadout = int(loadout)
                        round_rows.append(
                            {
                                "game_id": game_id,
                                "round_num": round_num,
                                "team": team,
                                "side": _side_from_sq(sq),
                                "won": won,
                                "buy_type": _buy_type_from_sq(sq),
                                "loadout_value": loadout,
                                "bank": bank,
                            }
                        )

    return {"economy_team": team_rows, "economy_rounds": round_rows}


def merge_match_pages(
    overview_html: str,
    performance_html: str,
    economy_html: str,
    *,
    vlr_match_id: int,
    source_url: str,
    event_fallback: dict[str, Any] | None = None,
) -> dict[str, Any]:
    overview = parse_overview(overview_html)
    name_to_id: dict[str, int] = {}
    for p in overview["player_map_stats"]:
        name_to_id[p["player_name"]] = p["player_id"]

    perf = parse_performance(performance_html, name_to_id)
    econ = parse_economy(economy_html)

    # Merge adv stats into player rows
    players = { (p["game_id"], p["player_id"]): p for p in overview["player_map_stats"] }
    for game_id, entries in perf["adv_stats"].items():
        for entry in entries:
            key = (game_id, entry["player_id"])
            if key not in players:
                continue
            for field in (
                "stat_2k",
                "stat_3k",
                "stat_4k",
                "stat_5k",
                "clutch_1v1",
                "clutch_1v2",
                "clutch_1v3",
                "clutch_1v4",
                "clutch_1v5",
                "econ",
                "plants",
                "defuses",
            ):
                if field in entry:
                    players[key][field] = entry[field]

    event_id = overview.get("event_id")
    event_name = overview.get("event_name")
    event_url = overview.get("event_url")
    if event_fallback:
        event_id = event_id or event_fallback.get("event_id")
        event_name = event_name or event_fallback.get("name")
        event_url = event_url or event_fallback.get("source_url")

    event = None
    if event_id is not None:
        event = {
            "event_id": event_id,
            "name": event_name or f"event-{event_id}",
            "dates": event_fallback.get("dates") if event_fallback else None,
            "source_url": event_url or f"https://www.vlr.gg/event/{event_id}",
        }

    return {
        "vlr_match_id": vlr_match_id,
        "event_id": event_id,
        "event": event,
        "stage": overview.get("stage"),
        "team_a": overview["team_a"],
        "team_b": overview["team_b"],
        "score_a": overview.get("score_a"),
        "score_b": overview.get("score_b"),
        "played_at": overview.get("played_at"),
        "patch": overview.get("patch"),
        "veto": overview.get("veto"),
        "source_url": source_url,
        "maps": overview["maps"],
        "player_map_stats": list(players.values()),
        "kill_matrix": perf["kill_matrix"],
        "economy_team": econ["economy_team"],
        "economy_rounds": econ["economy_rounds"],
    }


def discover_events(html: str) -> list[dict[str, Any]]:
    soup = _soup(html)
    out: list[dict[str, Any]] = []
    seen: set[int] = set()
    for a in soup.select("a.event-item[href*='/event/'], a.wf-card.event-item[href*='/event/']"):
        href = a.get("href") or ""
        m = _EVENT_HREF.search(href)
        if not m:
            continue
        event_id = int(m.group(1))
        slug = m.group(2)
        title_el = a.select_one(".event-item-title")
        name = _clean(title_el.get_text()) if title_el else _clean(a.get_text())
        if "Challengers" in name or "Game Changers" in name:
            continue
        if "challengers" in slug or "game-changers" in slug:
            continue
        if event_id in seen:
            continue
        seen.add(event_id)
        dates = None
        for item in a.select(".event-item-desc-item"):
            label = _clean(item.get_text())
            if "Dates" in label or re.search(r"\bJan\b|\bFeb\b|\bMar\b|\d{4}", label):
                # date text without the trailing "Dates" label word sometimes
                dates = label.replace("Dates", "").strip() or dates
        out.append(
            {
                "event_id": event_id,
                "slug": slug,
                "name": name,
                "dates": dates,
                "source_url": f"https://www.vlr.gg/event/{event_id}/{slug}",
            }
        )
    return out


def discover_completed_matches(html: str) -> list[dict[str, Any]]:
    soup = _soup(html)
    out: list[dict[str, Any]] = []
    seen: set[int] = set()
    for a in soup.select("a.wf-module-item.match-item"):
        status = a.select_one(".ml-status")
        status_text = _clean(status.get_text()) if status else ""
        if status_text and "Completed" not in status_text:
            continue
        href = a.get("href") or ""
        m = _MATCH_HREF.match(href)
        if not m:
            continue
        mid = int(m.group(1))
        if mid in seen:
            continue
        seen.add(mid)
        teams = [_clean(t.get_text()) for t in a.select(".match-item-vs-team-name .text-of")]
        out.append(
            {
                "vlr_match_id": mid,
                "path": href.split("?")[0],
                "team_a": teams[0] if teams else "",
                "team_b": teams[1] if len(teams) > 1 else "",
                "source_url": f"https://www.vlr.gg{href.split('?')[0]}",
            }
        )
    return out
