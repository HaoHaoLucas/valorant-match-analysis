"""Batch-predict winprob (including event rows) and write WPA fact parquet."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from lightgbm.catalog import iter_maps, load_catalog_rows
from lightgbm.columns import MODELS_DIR, ROOT, resolve_parquet
from lightgbm.constants import ROOT as LGB_ROOT
from lightgbm.labels import invalid_round_reasons
from lightgbm.normalize import normalize_round_clock

from .delta import audit_round
from .region import catalog_meta

OUT_DIR = ROOT / "exports" / "wpa"
SERVING_SIDECAR = ROOT / "exports" / "winprob" / "lightgbm" / "serving.json"
DEFAULT_MODEL_ID = "enhanced"
CHUNK = 80_000


def _teams(row: dict[str, Any]) -> tuple[str, str]:
    teams = row.get("teams")
    if isinstance(teams, list) and len(teams) >= 2:
        return str(teams[0]), str(teams[1])
    name = str(row.get("match_name") or "")
    if " vs " in name:
        a, b = name.split(" vs ", 1)
        return a.strip(), b.strip()
    return "A", "B"


def _import_train():
    lgb_dir = Path(LGB_ROOT) / "src" / "lightgbm"
    if str(lgb_dir) not in sys.path:
        sys.path.insert(0, str(lgb_dir))
    import train as train_mod

    return train_mod


def _resolve_model_id() -> str:
    if SERVING_SIDECAR.exists():
        try:
            payload = json.loads(SERVING_SIDECAR.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            payload = {}
        preferred = str((payload or {}).get("default_model") or DEFAULT_MODEL_ID)
        if (MODELS_DIR / f"{preferred}.pkl").exists():
            return preferred
    if (MODELS_DIR / f"{DEFAULT_MODEL_ID}.pkl").exists():
        return DEFAULT_MODEL_ID
    picks = sorted(MODELS_DIR.glob("*.pkl"))
    if not picks:
        raise SystemExit(f"no model pickle in {MODELS_DIR}")
    return picks[0].stem


def _predict_column(frame: pd.DataFrame, bundle: dict, train_mod: Any) -> np.ndarray:
    is_term = frame["is_terminal"].to_numpy(dtype=bool) if "is_terminal" in frame.columns else np.zeros(len(frame), dtype=bool)
    p = np.zeros(len(frame), dtype=float)
    live = np.flatnonzero(~is_term)
    n = len(live)
    for start in range(0, n, CHUNK):
        sl = live[start : start + CHUNK]
        sub = frame.iloc[sl]
        _, cal = train_mod.predict_ensemble(bundle, sub)
        p[sl] = np.asarray(cal, dtype=float)
        print(f"wpa predict {min(start + CHUNK, n)}/{n}", flush=True)
    if "y" in frame.columns:
        y = frame["y"].to_numpy(dtype=float)
        p[is_term] = y[is_term]
    return p


def _index_curves(slim: pd.DataFrame) -> dict[tuple[str, int], tuple[np.ndarray, np.ndarray]]:
    out: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}
    for (mid, rn), g in slim.groupby(["map_id", "round_num"], sort=False):
        g = g.sort_values("t")
        out[(str(mid), int(rn))] = (
            g["t"].to_numpy(dtype=float),
            g["p_atk"].to_numpy(dtype=float),
        )
    return out


def _stamp_rows(rows: list[dict[str, Any]], meta: dict[str, Any]) -> None:
    for row in rows:
        row.update(meta)


def build(out_dir: Path | None = None, model_id: str | None = None) -> dict[str, Any]:
    dest = Path(out_dir) if out_dir else OUT_DIR
    dest.mkdir(parents=True, exist_ok=True)
    parquet = resolve_parquet()
    if not parquet.exists():
        raise SystemExit(f"snapshots missing: {parquet}")

    model_key = model_id or _resolve_model_id()
    train_mod = _import_train()
    bundle_path = MODELS_DIR / f"{model_key}.pkl"
    if not bundle_path.exists():
        raise SystemExit(f"model pickle missing: {bundle_path}")
    print(f"wpa load snapshots {parquet}", flush=True)
    frame = pd.read_parquet(parquet)
    from map_meta import attach_time_and_agents

    frame, _ = attach_time_and_agents(frame)
    frame = frame.reset_index(drop=True)
    print(f"wpa load model {model_key}", flush=True)
    bundle = train_mod.load_booster_bundle(bundle_path)
    missing = [c for c in bundle["cols"] if c not in frame.columns]
    if missing:
        raise SystemExit(f"model {model_key} missing columns {missing[:8]}")
    p = _predict_column(frame, bundle, train_mod)
    slim = pd.DataFrame(
        {
            "map_id": frame["map_id"].astype(str).to_numpy(),
            "round_num": frame["round_num"].to_numpy(),
            "t": frame["t"].to_numpy(dtype=float),
            "p_atk": p,
        }
    )
    del frame
    print("wpa index curves", flush=True)
    curves = _index_curves(slim)
    del slim

    event_rows: list[dict[str, Any]] = []
    clutch_rows: list[dict[str, Any]] = []
    player_rows: list[dict[str, Any]] = []
    maps_read = 0
    skipped = 0
    catalog_rows = load_catalog_rows()

    for catalog, _path, replay in iter_maps():
        maps_read += 1
        map_id = str(catalog.get("map_id") or "")
        team_a, team_b = _teams(catalog)
        parsed = catalog_meta(catalog)
        start_date = str(catalog.get("start_date") or "")
        map_name = str(replay.get("map") or catalog.get("map_name") or "").strip().lower()
        base_meta = {
            "map_id": map_id,
            "series_id": catalog.get("series_id"),
            "map_name": map_name,
            "map_number": catalog.get("map_number"),
            "start_date": start_date,
            "event_id": catalog.get("event_id"),
            "event_name": parsed["event_name"],
            "stage": parsed["stage"],
            "tier": parsed["tier"],
            "region": parsed["region"],
            "stage_class": parsed["stage_class"],
            "match_name": catalog.get("match_name"),
            "team_a": team_a,
            "team_b": team_b,
        }
        for rnd in replay.get("rounds") or []:
            if invalid_round_reasons(rnd):
                skipped += 1
                continue
            round_num = int(rnd.get("roundNum") or 0)
            curve = curves.get((map_id, round_num))
            if curve is None:
                skipped += 1
                continue
            times, probs = curve
            rnd_n = normalize_round_clock(rnd, replay)
            audited = audit_round(
                rnd_n,
                replay,
                times,
                probs,
                team_a=team_a,
                team_b=team_b,
                normalized=True,
            )
            round_meta = {**base_meta, "round_num": round_num}
            _stamp_rows(audited["events"], round_meta)
            _stamp_rows(audited["clutches"], round_meta)
            _stamp_rows(audited["player_rounds"], round_meta)
            event_rows.extend(audited["events"])
            clutch_rows.extend(audited["clutches"])
            player_rows.extend(audited["player_rounds"])
        if maps_read % 25 == 0:
            print(f"wpa maps={maps_read} player_rounds={len(player_rows)}", flush=True)

    events_df = pd.DataFrame(event_rows)
    clutches_df = pd.DataFrame(clutch_rows)
    players_df = pd.DataFrame(player_rows)
    events_path = dest / "events.parquet"
    clutches_path = dest / "clutches.parquet"
    rounds_path = dest / "player_rounds.parquet"
    identity_path = dest / "players.parquet"
    events_df.to_parquet(events_path, index=False)
    clutches_df.to_parquet(clutches_path, index=False)
    players_df.to_parquet(rounds_path, index=False)

    identity_rows: list[dict[str, Any]] = []
    if not players_df.empty:
        for pid, sub in players_df.groupby(players_df["player_id"].astype(str), sort=False):
            work = sub.copy()
            work["_date"] = work["start_date"].astype(str)
            work = work.sort_values(["_date", "map_id"], ascending=[False, False])
            identity_rows.append(
                {
                    "player_id": str(pid),
                    "name": str(work["player_name"].iloc[0] or ""),
                    "team": str(work["team"].iloc[0] or ""),
                    "maps": int(sub["map_id"].nunique()),
                    "rounds": int(len(sub)),
                }
            )
    identity = pd.DataFrame(identity_rows)
    identity.to_parquet(identity_path, index=False)

    summary = {
        "model_id": model_key,
        "catalog_maps": len(catalog_rows),
        "maps_read": maps_read,
        "skipped_rounds": skipped,
        "events": int(len(events_df)),
        "clutches": int(len(clutches_df)),
        "player_rounds": int(len(players_df)),
        "players": int(len(identity)),
        "events_path": str(events_path),
        "clutches_path": str(clutches_path),
        "player_rounds_path": str(rounds_path),
        "players_path": str(identity_path),
    }
    (dest / "build_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
