"""Scan catalog replays and write rounds.parquet + positions.parquet."""

from __future__ import annotations

import json
from tempfile import TemporaryDirectory
from pathlib import Path
from typing import Any

from contextlib import closing
from crosswalk.build import catalog as read_catalog, replays
from crosswalk.store import database, export_dir, load, output_dir
from crosswalk.veto import steps
from lightgbm.constants import ROOT
from lightgbm.labels import invalid_round_reasons
from lightgbm.normalize import normalize_round_clock

from .extract import POSITION_OFFSETS_S, extract_positions, extract_round_facts

OUT_DIR = export_dir("team_analysis")


def _teams(row: dict[str, Any]) -> list[str]:
    teams = row.get("teams")
    if isinstance(teams, list) and len(teams) >= 2:
        return [str(teams[0]), str(teams[1])]
    name = str(row.get("match_name") or "")
    if " vs " in name:
        a, b = name.split(" vs ", 1)
        return [a.strip(), b.strip()]
    return ["A", "B"]


def _infer_tier(catalog: dict[str, Any]) -> str:
    raw = str(catalog.get("tier") or "").strip().upper()
    if raw in {"VCT", "VCL"}:
        return raw
    blob = f"{catalog.get('event_name') or ''} {catalog.get('circuit') or ''}".lower()
    if (
        str(catalog.get("event_name") or "").startswith("Challengers")
        or str(catalog.get("event_name") or "").startswith("VCL ")
        or "challengers" in blob
        or " vcl" in blob
    ):
        return "VCL"
    return "VCT"


def build(out_dir: Path | None = None) -> dict[str, Any]:
    try:
        import pandas as pd
    except ImportError as exc:
        raise SystemExit("pip install pandas pyarrow") from exc

    dest = output_dir("team_analysis", ROOT, out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    catalog_rows = read_catalog(ROOT)
    skipped = {}
    skipped_rounds = []
    crosswalk = load()
    links = crosswalk.get("maps", {})
    team_order_conflicts = crosswalk.get("team_order_conflicts", {})
    excluded_maps: list[dict[str, Any]] = []
    economy = {}
    if links:
        with closing(database()) as conn:
            for g, n, team, buy in conn.execute(
                "select game_id,round_num,team,buy_type from economy_rounds"
            ):
                key = {"$": "semi_eco", "$$": "semi_buy", "$$$": "full_buy"}.get(
                    buy, buy
                )
                if key in {"eco", "semi_eco", "semi_buy", "full_buy", "pistol"}:
                    economy[g, n, team] = "pistol" if n in (1, 13) else key
    round_rows: list[dict[str, Any]] = []
    pos_rows: list[dict[str, Any]] = []
    maps_read = 0
    dropped = 0

    for catalog, _path, replay in replays(ROOT, catalog_rows, skipped):
        maps_read += 1
        team_a, team_b = _teams(catalog)
        map_id = str(catalog.get("map_id") or "")
        if map_id in team_order_conflicts:
            skipped["team_order_conflict"] = skipped.get("team_order_conflict", 0) + 1
            excluded_maps.append(
                {
                    "map_id": map_id,
                    "team_a": team_a,
                    "team_b": team_b,
                    "reason": "team_order_conflict",
                    "conflict": team_order_conflicts[map_id],
                }
            )
            continue
        map_name = (
            str(replay.get("map") or catalog.get("map_name") or "").strip().lower()
        )
        link = links.get(map_id, {})
        abbrs = link.get("vlr_abbrs", [])
        pick_side = ""
        for step in steps(link.get("veto")):
            if step["map_name"] == map_name:
                if step["action"] == "decider":
                    pick_side = "decider"
                elif step["action"] == "pick" and step["team"] in abbrs:
                    pick_side = "AB"[abbrs.index(step["team"])]
        score = {"A": 0, "B": 0}
        winners = [rnd.get("winner") for rnd in replay.get("rounds", [])]
        meta = {
            "final_score_a": winners.count("A"),
            "final_score_b": winners.count("B"),
            "patch": link.get("patch", ""),
            "map_pick_side": pick_side,
            "map_id": map_id,
            "series_id": catalog.get("series_id"),
            "map_name": map_name,
            "map_number": catalog.get("map_number"),
            "start_date": catalog.get("start_date"),
            "tier": _infer_tier(catalog),
            "event_id": catalog.get("event_id"),
            "event_name": catalog.get("event_name"),
            "match_name": catalog.get("match_name"),
            "team_a": team_a,
            "team_b": team_b,
        }
        for rnd in replay.get("rounds") or []:
            if reasons := invalid_round_reasons(rnd):
                skipped_rounds.append(
                    dict(map_id=map_id, round_num=rnd.get("roundNum"), reasons=reasons)
                )
                dropped += 1
                continue
            rnd_n = normalize_round_clock(rnd, replay)
            facts = extract_round_facts(rnd_n, replay, normalized=True)
            if facts is None:
                skipped_rounds.append(
                    dict(
                        map_id=map_id,
                        round_num=rnd.get("roundNum"),
                        reasons=["invalid_normalized_round"],
                    )
                )
                dropped += 1
                continue
            for idx, side in enumerate("ab"):
                facts["vlr_buy_tier_" + side] = economy.get(
                    (
                        link.get("game_id"),
                        facts["round_num"],
                        abbrs[idx] if abbrs else "",
                    ),
                    "",
                )
            winner = str(facts["winner"])
            row = {
                **meta,
                **facts,
                "score_a": score["A"],
                "score_b": score["B"],
            }
            round_rows.append(row)
            for pos in extract_positions(
                rnd_n, replay, POSITION_OFFSETS_S, normalized=True
            ):
                pos_rows.append({"map_id": map_id, **pos})
            if winner in score:
                score[winner] += 1
        if maps_read % 50 == 0:
            print(
                f"team_analysis maps={maps_read} rounds={len(round_rows)}", flush=True
            )

    rounds_df = pd.DataFrame(round_rows)
    pos_df = pd.DataFrame(pos_rows)
    rounds_path = dest / "rounds.parquet"
    pos_path = dest / "positions.parquet"
    summary = {
        "catalog_maps": len(catalog_rows),
        "maps_read": maps_read,
        "skipped": skipped,
        "excluded_maps": excluded_maps,
        "rounds": int(len(rounds_df)),
        "position_rows": int(len(pos_df)),
        "dropped_rounds": dropped,
        "skipped_rounds": skipped_rounds,
        "crosswalk_built_at": crosswalk.get("built_at"),
        "rounds_path": rounds_path.name,
        "positions_path": pos_path.name,
    }
    with TemporaryDirectory(dir=dest) as temporary:
        staging = Path(temporary)
        rounds_df.to_parquet(staging / rounds_path.name, index=False)
        pos_df.to_parquet(staging / pos_path.name, index=False)
        (staging / "build_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        for name in (pos_path.name, rounds_path.name, "build_summary.json"):
            (staging / name).replace(dest / name)
    return summary
