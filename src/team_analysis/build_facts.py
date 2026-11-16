"""Scan catalog replays and write rounds.parquet + positions.parquet."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from lightgbm.catalog import iter_maps, load_catalog_rows
from lightgbm.constants import ROOT
from lightgbm.labels import invalid_round_reasons
from lightgbm.normalize import normalize_round_clock

from .extract import POSITION_OFFSETS_S, extract_positions, extract_round_facts

OUT_DIR = ROOT / "exports" / "team_analysis"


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

    dest = Path(out_dir) if out_dir else OUT_DIR
    dest.mkdir(parents=True, exist_ok=True)
    catalog_rows = load_catalog_rows()
    round_rows: list[dict[str, Any]] = []
    pos_rows: list[dict[str, Any]] = []
    maps_read = 0
    dropped = 0

    for catalog, _path, replay in iter_maps():
        maps_read += 1
        team_a, team_b = _teams(catalog)
        map_id = str(catalog.get("map_id") or "")
        map_name = str(replay.get("map") or catalog.get("map_name") or "").strip().lower()
        score = {"A": 0, "B": 0}
        meta = {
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
            if invalid_round_reasons(rnd):
                dropped += 1
                continue
            rnd_n = normalize_round_clock(rnd, replay)
            facts = extract_round_facts(rnd_n, replay, normalized=True)
            if facts is None:
                dropped += 1
                continue
            winner = str(facts["winner"])
            row = {
                **meta,
                **facts,
                "score_a": score["A"],
                "score_b": score["B"],
            }
            round_rows.append(row)
            for pos in extract_positions(rnd_n, replay, POSITION_OFFSETS_S, normalized=True):
                pos_rows.append({"map_id": map_id, **pos})
            if winner in score:
                score[winner] += 1
        if maps_read % 50 == 0:
            print(f"team_analysis maps={maps_read} rounds={len(round_rows)}", flush=True)

    rounds_df = pd.DataFrame(round_rows)
    pos_df = pd.DataFrame(pos_rows)
    rounds_path = dest / "rounds.parquet"
    pos_path = dest / "positions.parquet"
    rounds_df.to_parquet(rounds_path, index=False)
    pos_df.to_parquet(pos_path, index=False)
    summary = {
        "catalog_maps": len(catalog_rows),
        "maps_read": maps_read,
        "rounds": int(len(rounds_df)),
        "position_rows": int(len(pos_df)),
        "dropped_rounds": dropped,
        "rounds_path": str(rounds_path),
        "positions_path": str(pos_path),
    }
    (dest / "build_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
