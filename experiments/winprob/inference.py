"""Apply the development feature recipe to a new compatible RIB map, off the serving path."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.lightgbm.form_kd import add_kills_from_events
from src.lightgbm.labels import attacker_won, is_usable_round
from src.lightgbm.map_geometry import geometry_for
from src.lightgbm.normalize import normalize_round_clock
from src.lightgbm.protocol import KEYS, grid_mask
from src.lightgbm.round_features import (
    infer_tier,
    rounds_with_prior_scores,
    snapshot_features,
)

from .data import BASE, TAG, encoded_base
from .prior import day_features
from .replay import SPATIAL, map_record, project_map, roster_slots
from .revival import legacy_drops
from .spatial import EQUIPMENT, HEALTH, per_map
from .ultimate import NAMES, cast_features


def action_frame(entry, replay):
    """Exactly the training grid. No economic, position or HP interpolation."""
    rows = []
    kills, deaths = {}, {}
    geom = geometry_for(replay["map"], replay["bounds"])
    for raw, scores in rounds_with_prior_scores(replay["rounds"]):
        if is_usable_round(raw):
            rnd = normalize_round_clock(raw, replay)
            atk = rnd["attackerTeam"]
            defense = "B" if atk == "A" else "A"
            for sample, features in snapshot_features(
                rnd,
                replay,
                geom,
                prev_atk_rounds=scores[atk],
                prev_def_rounds=scores[defense],
                map_kills=kills,
                map_deaths=deaths,
                grid_only=True,
            ):
                rows.append(
                    {
                        "round_num": int(rnd["roundNum"]),
                        "y": attacker_won(rnd),
                        "attacker": atk,
                        "pause_ms_removed": float(rnd.get("_pause_ms_removed") or 0),
                        **sample,
                        **features,
                    }
                )
        add_kills_from_events(kills, deaths, raw.get("events") or [])
    if not rows:
        raise ValueError(f"no compatible grid for {entry['map_id']}")
    frame = pd.DataFrame(rows)
    frame["series_id"] = str(entry["series_id"])
    frame["map_id"] = entry["map_id"]
    frame["start_date"] = pd.Timestamp(entry["start_date"])
    frame["tier"] = infer_tier(entry)
    if not grid_mask(frame).all() or frame.duplicated(KEYS).any():
        raise ValueError("invalid map grid")
    if not np.allclose(frame.groupby("round_num").train_weight.sum(), 1.0):
        raise ValueError("invalid round weights")
    return frame


def frozen_margin(rows, target, history, prior):
    day = target.start_date
    if any(item["result"]["start_date"] >= day for item in history):
        raise ValueError("prior includes results on or after target date")
    features = day_features(history, [target], day)
    by_side = {
        side: features[target.map_id, side] @ prior["coef"] + prior["intercept"] for side in ("A", "B")
    }
    return rows.attacker.map(by_side).to_numpy(float)


def ultimate_block(rows, hp, events):
    result = {}
    for i, side in enumerate(("atk", "def")):
        block = np.zeros((len(rows), len(NAMES)), np.float32)
        block[:, [1, 4]] = np.nan
        for rn, idx in rows.groupby("round_num", sort=False).indices.items():
            group = (
                SimpleNamespace(action_ms=t, ability=a, slot=s)
                for _, r, t, a, label, s, _ in events
                if label == side and r == rn
            )
            block[idx] = cast_features(rows.action_ms.to_numpy(float)[idx], hp[idx, i] > 0, group)
        result.update({f"{side}_ult_{name}": block[:, j] for j, name in enumerate(NAMES)})
    return result


@dataclass
class MapInputs:
    rows: pd.DataFrame
    base: np.ndarray
    revised: np.ndarray
    corrected: np.ndarray
    groups: dict
    ultimate: dict
    record: object

    def matrix(self, recipe, columns, margin=None):
        if recipe.prior and (recipe.prior != "rib" or margin is None):
            raise ValueError("new RIB replay requires the frozen RIB prior")
        fields = self.corrected if recipe.correct else self.revised
        values = {col: fields[:, i] for i, col in enumerate(BASE)}
        groups = list(recipe.blocks) + (["quality"] if recipe.age == "quality" else [])
        for name in groups:
            values.update(self.groups[name])
        if recipe.ult:
            values.update(self.ultimate)
        if recipe.prior and not recipe.offset:
            values["prior_logit"] = margin
        return np.column_stack([values[c] for c in columns]), margin if recipe.offset else None


def project(entry, replay, artifact, categories):
    frame = action_frame(entry, replay)
    tags = frame[TAG + ["start_date"]].copy()
    revised = encoded_base(frame, artifact, categories)
    base = revised.copy()
    for name, value in legacy_drops(tags, roster_slots(replay), replay, frame).items():
        base[:, BASE.index(name)] = value
    slots = frame[HEALTH + EQUIPMENT].to_numpy(np.float32).reshape(-1, 2, 2, 5)
    if not np.array_equal((slots[:, 0] > 0).sum(axis=-1), tags[["atk_alive", "def_alive"]]):
        raise ValueError("unknown slot life in new replay")
    record, events, fixes = project_map(entry, replay, tags)
    fix = pd.DataFrame(fixes, columns=None if fixes else ["row"]).set_index("row", verify_integrity=True)
    corrected = revised.copy()
    if len(fix):
        corrected[np.ix_(fix.index.to_numpy(int), [BASE.index(c) for c in SPATIAL])] = fix[SPATIAL].to_numpy()
    blocks, _ = per_map(tags, corrected, slots, fix)
    # Training blocks are materialized as float32 before assembly of the tree matrix.
    blocks = {
        group: {key: np.asarray(val, np.float32) for key, val in cols.items()}
        for group, cols in blocks.items()
    }
    return MapInputs(
        tags, base, revised, corrected, blocks, ultimate_block(tags, slots[:, 0], events), map_record(record)
    )
