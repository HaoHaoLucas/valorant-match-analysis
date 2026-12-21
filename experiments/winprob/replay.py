"""Extract causal RIB events, map results and geometry corrections, one map at a time."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

import pandas as pd

from src.lightgbm.columns import POS_COLS, POS_CONTEXT
from src.lightgbm.features import (
    build_player_timelines,
    extract_features,
    snapshots_by_player,
)
from src.lightgbm.form_kd import add_kills_from_events
from src.lightgbm.history import MapResult, SideRound, rib_map_result
from src.lightgbm.index import RoundIndex
from src.lightgbm.map_geometry import geometry_for
from src.lightgbm.normalize import normalize_round_clock
from src.lightgbm.players import active_by_side
from src.lightgbm.protocol import file_digest

from .data import load, read, write

SPATIAL = POS_COLS + POS_CONTEXT + ["atk_min_dist_to_plant", "def_min_dist_to_plant"]
SLOTS = [(s, i) for s in ("atk", "def") for i in range(1, 6)]


def catalog(root):
    rows = {}
    with (root / "catalog.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                item = json.loads(line)
                rows[str(item["map_id"])] = item
    return rows


def path_for(root, row):
    relative = row.get("rel_path", "")
    if not relative or relative.startswith("details/"):
        pattern = f"*/*/{int(row['series_id'])}_*/m{int(row['map_number'])}_{row['map_name']}.json"
        matches = list(root.glob(pattern))
        if len(matches) != 1:
            raise ValueError(f"ambiguous canonical replay: {row['map_id']}")
        path = matches[0]
    else:
        path = root / relative
    path = path.resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"invalid replay path for {row['map_id']}")
    return path


def roster_slots(replay):
    agents = replay["agents"]
    slots = {
        side: sorted(ids, key=lambda pid: (str(agents[pid]).lower(), pid))
        for side, ids in active_by_side(replay).items()
    }
    if any(len(pids) != 5 for pids in slots.values()):
        raise ValueError("expected five active agents on each side")
    return slots


def outside(events, geom):
    for e in events:
        if e["type"] == "snapshot" and e.get("pos"):
            x, y = e["pos"].get("x"), e["pos"].get("y")
            if (
                x is None
                or y is None
                or not (geom.min_x <= x <= geom.max_x and geom.min_y <= y <= geom.max_y)
            ):
                return True
    return False


def correct_rows(rnd, replay, geom, rows):
    """Replay only affected rounds. Selection for recomputation is never a feature."""
    rnd = normalize_round_clock(rnd, replay)
    events = rnd["events"]
    timelines = build_player_timelines(rnd, replay)
    snaps = snapshots_by_player(events)
    index = RoundIndex(events, replay, rnd["freezetimeEndT"], rnd["attackerTeam"])
    for row in rows.itertuples():
        feat = extract_features(
            rnd=rnd,
            replay=replay,
            timelines=timelines,
            snaps=snaps,
            index=index,
            t=float(row.t),
            prev_atk_rounds=0,
            prev_def_rounds=0,
            geometry=geom,
            map_kills={},
            map_deaths={},
            spatial_v5=True,
        )
        if (feat["atk_alive"], feat["def_alive"]) != (row.atk_alive, row.def_alive):
            raise ValueError("position cleanup changed life totals")
        patch = {"row": row.Index, **{k: feat[k] for k in SPATIAL}}
        for side, i in SLOTS:
            for stem in ("position_class", "speed", "dist_site_min", "dist_spike", "pos_age"):
                k = f"{side}_{stem}_{i}"
                patch[k] = feat[k]
        yield patch


def project_map(entry, replay, rows):
    slots = roster_slots(replay)
    result = rib_map_result(entry, replay)
    if result is None:
        raise ValueError(f"no valid result for {entry['map_id']}")
    # Never use player handles as persistent IDs, including for roster continuity.
    result = replace(result, roster_a=tuple(slots["A"]), roster_b=tuple(slots["B"]))
    if result.map_name != rows["map"].iat[0] or result.start_date != str(rows.start_date.iat[0].date()):
        raise ValueError(f"replay version mismatch for {entry['map_id']}")
    geom = geometry_for(result.map_name, replay["bounds"], spatial_v5=True)
    kills, deaths, casts, fixes = {}, {}, [], []
    played = {rn: rr for rn, rr in rows.groupby("round_num", sort=False)}
    for rnd in replay["rounds"]:
        events = rnd.get("events", [])
        add_kills_from_events(kills, deaths, events)
        rn = int(rnd["roundNum"])
        if rn not in played:
            continue
        rr = played.pop(rn)
        attack = str(rnd["attackerTeam"])
        freeze = float(rnd["freezetimeEndT"])
        if (
            attack != rr.attacker.iat[0]
            or int(rnd["winner"] == attack) != rr.y.iat[0]
            or abs(rr.t.iat[0] + rr.pause_ms_removed.iat[0] - freeze) > 1e-4
        ):
            raise ValueError(f"wrong round or clock: {entry['map_id']} r{rn}")
        if result.map_name == "abyss" or outside(events, geom):
            fixes.extend(correct_rows(rnd, replay, geom, rr))
        for e in events:
            if e["type"] != "ability" or not e.get("ability"):
                continue
            pid = str(e.get("actorId"))
            if pid not in replay["agents"]:
                continue
            team = replay["roster"][pid]["team"]
            casts.append(
                (
                    entry["map_id"],
                    rn,
                    float(e["t"]) - freeze,
                    str(e["ability"]),
                    "atk" if team == attack else "def",
                    slots[team].index(pid),
                    pid,
                )
            )
    if played:
        raise ValueError(f"missing rounds in {entry['map_id']}")
    stats = {
        pid: [kills.get(pid, 0), deaths.get(pid, 0), len(result.side_rounds) / 2]
        for pid in slots["A"] + slots["B"]
    }
    return {"result": asdict(result), "players": stats}, casts, fixes


def map_record(row):
    values = row["result"]
    return MapResult(
        **{
            **values,
            "side_rounds": tuple(SideRound(**s) for s in values["side_rounds"]),
            "roster_a": tuple(values["roster_a"]),
            "roster_b": tuple(values["roster_b"]),
        }
    )


def extract(run, rib, *, frame=None, manifest="manifest.json"):
    data = load(run) if frame is None else frame
    root = run / "rib"
    root.mkdir(exist_ok=True)
    if (root / "inputs.json").exists():
        raise FileExistsError("RIB projection already complete")
    rows = catalog(rib)
    maps, fixes, casts, hashes = [], [], [], {}
    for mid, group in data.groupby("map_id", sort=False):
        entry = rows[mid]
        if str(entry["series_id"]) != group.series_id.iat[0]:
            raise ValueError("unexpected series in replay projection")
        payload = path_for(rib, entry).read_bytes()
        hashes[mid] = hashlib.sha256(payload).hexdigest()
        history, abilities, corrections = project_map(entry, json.loads(payload)["replayData"], group)
        maps.append(history)
        fixes.extend(corrections)
        casts.extend(abilities)
        if len(maps) % 100 == 0:
            print(f"RIB {len(maps)} maps, {len(fixes)} ticks checked", flush=True)
    write(root / "history.json", maps)
    fix = pd.DataFrame(fixes, columns=None if fixes else ["row"])
    fix.to_parquet(root / "corrections.parquet", index=False)
    events = pd.DataFrame(
        casts, columns=["map_id", "round_num", "action_ms", "ability", "side", "slot", "pid"]
    )
    events.to_parquet(root / "casts.parquet", index=False)
    write(
        root / "inputs.json",
        {
            "manifest": file_digest(run / manifest),
            "maps": hashes,
            "checked_ticks": len(fix),
            "cast_counts": dict(Counter(events.ability)),
            "hashes": {
                n: file_digest(root / n) for n in ("casts.parquet", "history.json", "corrections.parquet")
            },
        },
    )
    print(f"projected {len(maps)} maps, {len(fix)} corrected or audited ticks", flush=True)


def checked_inputs(run):
    root = run / "rib"
    meta = read(root / "inputs.json")
    if meta["manifest"] != file_digest(run / "manifest.json") or any(
        file_digest(root / n) != h for n, h in meta["hashes"].items()
    ):
        raise ValueError("RIB projection contract mismatch")
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--rib", type=Path, required=True)
    extract(**vars(parser.parse_args()))
