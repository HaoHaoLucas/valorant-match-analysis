"""Build causal snapshots parquet and the preprocessing audit report."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from lightgbm.ability_cd import ABILITY_TABLE_VERSION, AbilityClock
from lightgbm.columns import FEATURE_SCHEMA_VERSION
from lightgbm.map_geometry import GEOMETRY_VERSION, geometry_for
from lightgbm.audit import empty_counters, split_name, write_audit
from lightgbm.catalog import iter_maps, load_catalog_rows
from lightgbm.constants import LONG_FREEZE_MS, OUT_DIR, TARGET_FREEZE_MS
from lightgbm.features import build_player_timelines, extract_features, snapshots_by_player
from lightgbm.form_kd import add_kills_from_events
from lightgbm.index import RoundIndex
from lightgbm.labels import attacker_won, invalid_round_reasons
from lightgbm.normalize import normalize_round_clock
from lightgbm.players import active_player_ids
from lightgbm.sample import sample_times


def _infer_tier(catalog: dict[str, Any]) -> str:
    raw = str(catalog.get("tier") or "").strip().upper()
    if raw in {"VCT", "VCL"}:
        return raw
    blob = f"{catalog.get('event_name') or ''} {catalog.get('circuit') or ''}".lower()
    if "challengers" in blob or "vcl" in blob:
        return "VCL"
    return "VCT"


def ordered_rounds(raw_rounds: object) -> list[dict[str, Any]]:
    """Sort numeric roundNum while preserving source order for malformed ties."""
    if not isinstance(raw_rounds, list):
        return []
    items = [(pos, rnd) for pos, rnd in enumerate(raw_rounds) if isinstance(rnd, dict)]

    def key(item: tuple[int, dict[str, Any]]) -> tuple[int, float, int]:
        pos, rnd = item
        number = rnd.get("roundNum")
        if isinstance(number, (int, float)):
            return 0, float(number), pos
        return 1, float(pos), pos

    return [rnd for _pos, rnd in sorted(items, key=key)]


def rounds_with_prior_scores(raw_rounds: object) -> list[tuple[dict[str, Any], dict[str, int]]]:
    """Return ordered rounds with scores before them, counting every A/B winner."""
    score = {"A": 0, "B": 0}
    out: list[tuple[dict[str, Any], dict[str, int]]] = []
    for rnd in ordered_rounds(raw_rounds):
        out.append((rnd, dict(score)))
        winner = str(rnd.get("winner") or "")
        if winner in score:
            score[winner] += 1
    return out


def merge_snapshot_parts(parts: Iterable[Path], destination: Path) -> None:
    """Merge bounded parquet batches without reconstructing the full frame.

    The raw snapshot table is large enough that ``DataFrame(rows)`` for every
    map can exhaust a workstation before parquet is written.  Schema unification
    reads only part metadata, then streams one completed batch at a time into a
    single temporary parquet that can be atomically published by the caller.
    """
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise SystemExit("pip install pyarrow") from exc

    part_paths = [Path(part) for part in parts]
    if not part_paths:
        raise ValueError("cannot merge an empty snapshot build")
    schema = pa.unify_schemas([pq.ParquetFile(part).schema_arrow for part in part_paths])
    writer = pq.ParquetWriter(destination, schema)
    try:
        for part in part_paths:
            table = pq.read_table(part)
            arrays = []
            for field in schema:
                if field.name not in table.column_names:
                    arrays.append(pa.nulls(len(table), type=field.type))
                    continue
                column = table.column(field.name)
                if column.type != field.type:
                    column = column.cast(field.type, safe=False)
                arrays.append(column)
            writer.write_table(pa.Table.from_arrays(arrays, schema=schema))
    finally:
        writer.close()


def build() -> dict[str, Any]:
    try:
        import pandas as pd
    except ImportError as exc:
        raise SystemExit("pip install pandas pyarrow") from exc

    catalog_rows = load_catalog_rows()
    stats = empty_counters()
    stats["catalog_unique_maps"] = len(catalog_rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    batch_dir = Path(tempfile.mkdtemp(prefix=".snapshots-build-", dir=OUT_DIR))
    part_paths: list[Path] = []
    flushed_rows = 0
    main_eval_rows = 0

    def flush_rows() -> None:
        nonlocal flushed_rows, main_eval_rows
        if not rows:
            return
        batch = pd.DataFrame(rows)
        part_path = batch_dir / f"part-{len(part_paths):05d}.parquet"
        batch.to_parquet(part_path, index=False)
        part_paths.append(part_path)
        flushed_rows += int(len(batch))
        main_eval_rows += int(batch["is_main_eval"].sum())
        rows.clear()

    for catalog, path, replay in iter_maps():
        stats["maps_read"] += 1
        agents = replay.get("agents") or {}
        roster = replay.get("roster") or {}
        stats["agent_counts"][len(agents)] += 1
        stats["roster_counts"][len(roster)] += 1
        if len(agents) != 10:
            stats["all_maps_ten_agents"] = False
        if len(roster) == 11:
            stats["roster_11_maps"] += 1

        event_name = catalog.get("event_name")
        split = split_name(event_name)
        tier = _infer_tier(catalog)
        circuit = str(catalog.get("circuit") or "")
        map_id = catalog.get("map_id")
        series_id = catalog.get("series_id")
        map_name = replay.get("map") or catalog.get("map_name")
        # Replay files are usually ordered, but score features must not depend
        # on that incidental order. Keep original order as the stable tie-break.
        round_contexts = rounds_with_prior_scores(replay.get("rounds") or [])
        geom = geometry_for(map_name, replay.get("bounds"))
        map_kills: dict[str, float] = {}
        map_deaths: dict[str, float] = {}
        usable: list[dict[str, Any]] = []

        for rnd, score_before in round_contexts:
            # Scores reflect every earlier round with a valid winner, including
            # rounds excluded from training due to other malformed fields.
            ps = rnd.get("playerStates") or {}
            n_ps = len(ps)
            if n_ps != 10:
                stats["playerstates_not_10"] += 1
            if n_ps == 11:
                stats["playerstates_11"] += 1
                if len(stats["eleven_playerstate_rounds"]) < 120:
                    stats["eleven_playerstate_rounds"].append(
                        {
                            "map_id": map_id,
                            "round_num": rnd.get("roundNum"),
                            "playerstates": n_ps,
                            "agents": len(active_player_ids(replay)),
                            "roster": len(roster),
                        }
                    )

            freeze = rnd.get("freezetimeEndT")
            if isinstance(freeze, (int, float)):
                if freeze > LONG_FREEZE_MS:
                    stats["long_freeze_rounds"] += 1
                if freeze > 90_000:
                    stats["freeze_gt_90s"] += 1
                if freeze > stats["freeze_max_ms"]:
                    stats["freeze_max_ms"] = float(freeze)
                    stats["freeze_max_map_round"] = f"{map_id} r{rnd.get('roundNum')}"

            win_type = rnd.get("winType")
            stats["win_type_counts"][str(win_type)] += 1
            reasons = invalid_round_reasons(rnd)
            if reasons:
                stats["dropped_rounds"] += 1
                stats["dropped"].append(
                    {
                        "map_id": map_id,
                        "event_name": event_name,
                        "rel_path": str(path.relative_to(ROOT)).replace("\\", "/"),
                        "round_num": rnd.get("roundNum"),
                        "reasons": reasons,
                        "winner": rnd.get("winner"),
                        "winType": win_type,
                        "attackerTeam": rnd.get("attackerTeam"),
                        "freezetimeEndT": rnd.get("freezetimeEndT"),
                    }
                )
                add_kills_from_events(map_kills, map_deaths, rnd.get("events") or [])
                continue

            attacker = rnd["attackerTeam"]
            defender = "B" if attacker == "A" else "A"
            y = attacker_won(rnd)
            stats["usable_rounds"] += 1
            if tier == "VCL":
                stats["vcl_usable"] += 1
            else:
                stats["vct_usable"] += 1
            if split == "china":
                stats["china_usable"] += 1
                stats["china_attacker_wins"] += y
            else:
                stats["train_usable"] += 1
                stats["train_attacker_wins"] += y

            rnd = normalize_round_clock(rnd, replay)
            pause_ms = float(rnd.get("_pause_ms_removed") or 0)
            stats["pause_ms_removed"] += pause_ms
            freeze_n = float(rnd["freezetimeEndT"])
            orig_freeze = float(rnd.get("_freeze_ms_original") or freeze_n)
            if orig_freeze > TARGET_FREEZE_MS + 1 and freeze_n <= TARGET_FREEZE_MS + 1:
                stats["rounds_snapped_to_45s"] += 1
            if freeze_n > TARGET_FREEZE_MS + 1:
                stats["freeze_gt_45s_after"] += 1

            usable.append(
                {
                    "rnd": rnd,
                    "y": y,
                    "n_ps": n_ps,
                    "pause_ms": pause_ms,
                    "orig_freeze": orig_freeze,
                    "attacker": attacker,
                    "defender": defender,
                    "map_kills": dict(map_kills),
                    "map_deaths": dict(map_deaths),
                    "prev_atk_rounds": score_before[attacker],
                    "prev_def_rounds": score_before[defender],
                }
            )
            add_kills_from_events(map_kills, map_deaths, rnd.get("events") or [])

        for item in usable:
            rnd = item["rnd"]
            attacker = item["attacker"]
            defender = item["defender"]
            timelines = build_player_timelines(rnd, replay)
            events = rnd.get("events") or []
            snaps = snapshots_by_player(events)
            freeze = float(rnd["freezetimeEndT"])
            index = RoundIndex(events, replay, freeze, str(attacker))
            clock = AbilityClock(events, replay, freeze)
            samples = sample_times(rnd, replay)
            for sample in samples:
                t = sample["t"]
                feats = extract_features(
                    rnd=rnd,
                    replay=replay,
                    timelines=timelines,
                    snaps=snaps,
                    index=index,
                    t=t,
                    prev_atk_rounds=item["prev_atk_rounds"],
                    prev_def_rounds=item["prev_def_rounds"],
                    ability_clock=clock,
                    geometry=geom,
                    map_kills=item["map_kills"],
                    map_deaths=item["map_deaths"],
                )
                row = {
                    "event_name": event_name,
                    "split": split,
                    "tier": tier,
                    "circuit": circuit,
                    "series_id": series_id,
                    "map_id": map_id,
                    "map_name": map_name,
                    "round_num": rnd.get("roundNum"),
                    "t": t,
                    "y": item["y"],
                    "attacker": attacker,
                    "winner": rnd.get("winner"),
                    "active_players": len(active_player_ids(replay)),
                    "playerstates_ids": item["n_ps"],
                    "roster_ids": len(roster),
                    "pause_ms_removed": item["pause_ms"],
                    "freeze_ms_original": item["orig_freeze"],
                    **sample,
                    **feats,
                }
                rows.append(row)
                if len(rows) >= 25_000:
                    flush_rows()

        if stats["maps_read"] % 25 == 0:
            print(f"maps {stats['maps_read']} rows {flushed_rows + len(rows)}", flush=True)

    flush_rows()
    parquet_path = OUT_DIR / "snapshots.parquet"
    tmp_path = batch_dir / "snapshots.parquet"
    try:
        merge_snapshot_parts(part_paths, tmp_path)
        tmp_path.replace(parquet_path)
    except PermissionError as exc:
        raise RuntimeError(f"could not atomically replace {parquet_path}; staged file is {tmp_path}") from exc
    shutil.rmtree(batch_dir)

    stats["snapshot_rows"] = int(flushed_rows)
    stats["main_eval_rows"] = int(main_eval_rows)
    stats["train_attacker_rate"] = (
        stats["train_attacker_wins"] / stats["train_usable"] if stats["train_usable"] else None
    )
    stats["china_attacker_rate"] = (
        stats["china_attacker_wins"] / stats["china_usable"] if stats["china_usable"] else None
    )
    stats["win_type_counts"] = dict(stats["win_type_counts"])
    stats["agent_counts"] = dict(stats["agent_counts"])
    stats["roster_counts"] = dict(stats["roster_counts"])
    stats["parquet"] = str(parquet_path.relative_to(ROOT)).replace("\\", "/")
    write_audit(stats)
    (OUT_DIR / "build_summary.json").write_text(
        json.dumps(
            {
                "parquet": stats["parquet"],
                "rows": stats["snapshot_rows"],
                "main_eval_rows": stats["main_eval_rows"],
                "usable_rounds": stats["usable_rounds"],
                "dropped_rounds": stats["dropped_rounds"],
                "train_usable": stats["train_usable"],
                "china_usable": stats["china_usable"],
                "vct_usable": stats.get("vct_usable"),
                "vcl_usable": stats.get("vcl_usable"),
                "train_attacker_rate": stats["train_attacker_rate"],
                "china_attacker_rate": stats["china_attacker_rate"],
                "pause_ms_removed": stats["pause_ms_removed"],
                "rounds_snapped_to_45s": stats["rounds_snapped_to_45s"],
                "freeze_gt_45s_after": stats["freeze_gt_45s_after"],
                "geometry_version": GEOMETRY_VERSION,
                "ability_table_version": ABILITY_TABLE_VERSION,
                "feature_schema_version": FEATURE_SCHEMA_VERSION,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build winprob snapshots and audit")
    parser.parse_args()
    stats = build()
    print(
        json.dumps(
            {
                "dropped_rounds": stats["dropped_rounds"],
                "usable_rounds": stats["usable_rounds"],
                "train_usable": stats["train_usable"],
                "china_usable": stats["china_usable"],
                "timeExpired": stats["win_type_counts"].get("timeExpired"),
                "playerstates_11": stats["playerstates_11"],
                "long_freeze_rounds": stats["long_freeze_rounds"],
                "pause_ms_removed": stats["pause_ms_removed"],
                "rounds_snapped_to_45s": stats["rounds_snapped_to_45s"],
                "rows": stats["snapshot_rows"],
                "parquet": stats["parquet"],
                "audit": "exports/winprob/lightgbm/audit.md",
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
