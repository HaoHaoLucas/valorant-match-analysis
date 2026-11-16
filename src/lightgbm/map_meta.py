"""Map-level dates and A/B agent locks. Join onto snapshots at train time."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    from .columns import (
        AGENT_POOL_PATH,
        OUT_DIR,
        PARQUET,
        PID_POOL_PATH,
        ROOT,
        SPLIT_MANIFEST,
        WEAPON_POOL_PATH,
    )
    from .constants import ALIVE_SLOTS, SPIKE_MS_HINT, VCT_DIR, WEAPON_POOL
except ImportError:
    from columns import (
        AGENT_POOL_PATH,
        OUT_DIR,
        PARQUET,
        PID_POOL_PATH,
        ROOT,
        SPLIT_MANIFEST,
        WEAPON_POOL_PATH,
    )
    from constants import ALIVE_SLOTS, SPIKE_MS_HINT, VCT_DIR, WEAPON_POOL

try:
    from .splits import DEVELOPMENT, LOCKED_REPORT_ONLY, attach_split_manifest, infer_tier
except ImportError:
    from splits import DEVELOPMENT, LOCKED_REPORT_ONLY, attach_split_manifest, infer_tier

PAD_ID = 0
UNK_ID = 1
UNK_NAME = "UNK"

META_PATH = OUT_DIR / "map_meta.parquet"


def _load_catalog_rows() -> list[dict[str, Any]]:
    # catalog.jsonl is append-only during harvesting. Its documented contract is
    # that a later row replaces an earlier row for the same map_id.
    by_map_id: dict[str, dict[str, Any]] = {}
    with (VCT_DIR / "catalog.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            map_id = str(row.get("map_id") or "")
            if not map_id:
                continue
            by_map_id[map_id] = row
    return list(by_map_id.values())


def _resolve(row: dict[str, Any]) -> Path | None:
    rel = row.get("rel_path")
    if isinstance(rel, str) and rel:
        candidate = VCT_DIR / rel.replace("\\", "/")
        if candidate.exists():
            return candidate
    details = row.get("details_file")
    if isinstance(details, str) and details:
        candidate = ROOT / details.replace("\\", "/")
        if candidate.exists():
            return candidate
    return None


def build_map_meta(*, path: Path | None = None) -> pd.DataFrame:
    records = []
    for row in _load_catalog_rows():
        replay_path = _resolve(row)
        if replay_path is None:
            continue
        payload = json.loads(replay_path.read_text(encoding="utf-8"))
        replay = payload.get("replayData") if isinstance(payload, dict) else None
        if not isinstance(replay, dict):
            continue
        agents = {str(k): str(v).lower() for k, v in (replay.get("agents") or {}).items()}
        roster = replay.get("roster") or {}
        side_agents: dict[str, list[str]] = {"A": [], "B": []}
        for pid, agent in agents.items():
            info = roster.get(pid) or {}
            team = info.get("team") if isinstance(info, dict) else None
            if team in side_agents:
                side_agents[team].append(agent)
        records.append(
            {
                "map_id": row.get("map_id"),
                "start_date": row.get("start_date"),
                "series_id": row.get("series_id"),
                "agents_A": ",".join(sorted(side_agents["A"])),
                "agents_B": ",".join(sorted(side_agents["B"])),
            }
        )
    meta = pd.DataFrame(records)
    dest = Path(path) if path is not None else META_PATH
    dest.parent.mkdir(parents=True, exist_ok=True)
    meta.to_parquet(dest, index=False)
    return meta


def load_map_meta(*, path: Path | None = None, rebuild: bool = False) -> pd.DataFrame:
    """Load map metadata from an explicit artifact path when supplied."""
    if path is not None:
        src = Path(path)
        if rebuild:
            return build_map_meta(path=src)
        if not src.is_file():
            raise FileNotFoundError(f"map metadata is missing: {src}")
        return pd.read_parquet(src)
    src = META_PATH
    if rebuild or not src.exists():
        return build_map_meta(path=src)
    return pd.read_parquet(src)


def agent_id_map(pool: list[str]) -> dict[str, int]:
    """0 is padding (dead / empty). 1 is UNK. Known agents start at 2."""
    return {name: i + 2 for i, name in enumerate(pool)}


def weapon_id_map(pool: list[str] | None = None) -> dict[str, int]:
    """0 is padding / no gun. 1 is UNK. Known guns start at 2."""
    names = list(pool) if pool is not None else list(WEAPON_POOL)
    return {name: i + 2 for i, name in enumerate(names)}


def weapon_unk_id() -> int:
    return UNK_ID


def weapon_other_id() -> int:
    """Back-compat alias for the UNK weapon code when using the code-default pool."""
    return UNK_ID


def _id_categories(pool: list[str]) -> list[int]:
    return list(range(0, len(pool) + 2))


def load_agent_pool(path: Path | None = None) -> list[str]:
    dest = path if path is not None else AGENT_POOL_PATH
    return [str(x) for x in json.loads(dest.read_text(encoding="utf-8")) if str(x) and str(x) != UNK_NAME]


def load_weapon_pool(path: Path | None = None) -> list[str]:
    dest = path if path is not None else WEAPON_POOL_PATH
    return [str(x) for x in json.loads(dest.read_text(encoding="utf-8")) if str(x) and str(x) != UNK_NAME]


def load_pid_pool(path: Path | None = None) -> list[str]:
    dest = path if path is not None else PID_POOL_PATH
    return [str(x) for x in json.loads(dest.read_text(encoding="utf-8")) if str(x) and str(x) != UNK_NAME]


def pid_id_map(pool: list[str]) -> dict[str, int]:
    """0 is padding / empty slot. 1 is UNK. Known rib.gg playerIds start at 2."""
    return {name: i + 2 for i, name in enumerate(pool)}


def _development_series_ids(manifest: dict[str, Any]) -> set[str]:
    return {str(row["series_id"]) for row in manifest.get("series") or [] if row.get("role") == DEVELOPMENT}


def agents_in_development(meta: pd.DataFrame, series_ids: set[str]) -> list[str]:
    names: set[str] = set()
    sid = meta["series_id"].astype(str)
    for row in meta.loc[sid.isin(series_ids)].itertuples(index=False):
        for blob in (getattr(row, "agents_A", ""), getattr(row, "agents_B", "")):
            for part in str(blob or "").split(","):
                name = part.strip().lower()
                if name and name != UNK_NAME:
                    names.add(name)
    return sorted(names)


def weapons_in_development(frame: pd.DataFrame | None, series_ids: set[str]) -> list[str]:
    if frame is None or "series_id" not in frame.columns:
        return list(WEAPON_POOL)
    mask = frame["series_id"].astype(str).isin(series_ids)
    names: set[str] = set()
    for side in ("atk", "def"):
        for i in range(1, ALIVE_SLOTS + 1):
            col = f"{side}_weapon_{i}"
            if col not in frame.columns:
                continue
            for val in frame.loc[mask, col].fillna("").astype(str):
                name = val.strip().lower()
                if name and name != UNK_NAME:
                    names.add(name)
    return sorted(names) if names else list(WEAPON_POOL)


def pids_in_development(frame: pd.DataFrame | None, series_ids: set[str]) -> list[str]:
    if frame is None or "series_id" not in frame.columns:
        return []
    mask = frame["series_id"].astype(str).isin(series_ids)
    names: set[str] = set()
    for side in ("atk", "def"):
        for i in range(1, ALIVE_SLOTS + 1):
            col = f"{side}_pid_{i}"
            if col not in frame.columns:
                continue
            for val in frame.loc[mask, col].fillna("").astype(str):
                pid = val.strip()
                if pid and pid != UNK_NAME:
                    names.add(pid)
    return sorted(names)


def freeze_pid_vocab(
    manifest: dict[str, Any],
    *,
    frame: pd.DataFrame | None = None,
    pid_path: Path | None = None,
    rebuild: bool = False,
) -> list[str]:
    """Freeze rib.gg playerIds from development series. Unseen later maps to UNK."""
    dest = pid_path if pid_path is not None else PID_POOL_PATH
    if dest.exists() and not rebuild:
        return load_pid_pool(dest)
    has_pid = frame is not None and any(
        f"{side}_pid_{i}" in frame.columns
        for side in ("atk", "def")
        for i in range(1, ALIVE_SLOTS + 1)
    )
    if not has_pid:
        return []
    series_ids = _development_series_ids(manifest)
    pids = pids_in_development(frame, series_ids)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(pids, ensure_ascii=False, indent=2), encoding="utf-8")
    return pids


def freeze_development_vocabs(
    manifest: dict[str, Any],
    *,
    meta: pd.DataFrame | None = None,
    frame: pd.DataFrame | None = None,
    agent_path: Path | None = None,
    weapon_path: Path | None = None,
    rebuild: bool = False,
) -> tuple[list[str], list[str]]:
    """Freeze agent/weapon names from development series. Unseen later maps to UNK."""
    agents_file = agent_path if agent_path is not None else AGENT_POOL_PATH
    weapons_file = weapon_path if weapon_path is not None else WEAPON_POOL_PATH
    if agents_file.exists() and weapons_file.exists() and not rebuild:
        return load_agent_pool(agents_file), load_weapon_pool(weapons_file)
    if meta is None:
        meta = load_map_meta()
    series_ids = _development_series_ids(manifest)
    agents = agents_in_development(meta, series_ids)
    weapons = weapons_in_development(frame, series_ids)
    agents_file.parent.mkdir(parents=True, exist_ok=True)
    if rebuild or not agents_file.exists():
        agents_file.write_text(json.dumps(agents, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        agents = load_agent_pool(agents_file)
    if rebuild or not weapons_file.exists():
        weapons_file.write_text(json.dumps(weapons, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        weapons = load_weapon_pool(weapons_file)
    return agents, weapons


def series_frame_for_manifest(
    parquet_path: Path | None = None,
    *,
    meta: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Series-level table from parquet ids + catalog dates (cheap; no full-row load)."""
    src = parquet_path if parquet_path is not None else PARQUET
    cols = ["series_id", "event_name", "tier", "circuit", "is_main_eval", "sample_kind"]
    part = pd.read_parquet(src, columns=cols)
    if "is_main_eval" in part.columns:
        part = part[part["is_main_eval"]]
    if "sample_kind" in part.columns:
        part = part[part["sample_kind"] != "event"]
    series = part.groupby("series_id", as_index=False).first()
    if meta is None:
        meta = load_map_meta()
    dates = meta[["series_id", "start_date"]].drop_duplicates("series_id")
    dates["series_id"] = dates["series_id"].astype(str)
    series["series_id"] = series["series_id"].astype(str)
    out = series.merge(dates, on="series_id", how="left")
    if out["start_date"].isna().any():
        missing = out.loc[out["start_date"].isna(), "series_id"].tolist()
        raise ValueError(f"parquet series missing start_date in map_meta: {missing[:10]}")
    return out


def write_split_manifest(
    *,
    parquet_path: Path | None = None,
    manifest_path: Path | None = None,
    rebuild: bool = False,
    n_folds: int = 5,
) -> dict[str, Any]:
    try:
        from .splits import create_split_manifest, load_split_manifest
    except ImportError:
        from splits import create_split_manifest, load_split_manifest

    dest = manifest_path if manifest_path is not None else SPLIT_MANIFEST
    src = parquet_path if parquet_path is not None else PARQUET
    if dest.exists() and dest.stat().st_size > 0 and not rebuild:
        return load_split_manifest(dest)
    # A rebuilt manifest must use catalog metadata built under the same
    # last-map_id-wins rule, rather than stale persisted map metadata.
    meta = load_map_meta(rebuild=rebuild)
    series = series_frame_for_manifest(src, meta=meta)
    payload = create_split_manifest(series, dest, n_folds=n_folds)
    vocab_cols = ["series_id"] + [
        f"{side}_weapon_{i}" for side in ("atk", "def") for i in range(1, ALIVE_SLOTS + 1)
    ] + [
        f"{side}_pid_{i}" for side in ("atk", "def") for i in range(1, ALIVE_SLOTS + 1)
    ]
    vocab_frame = pd.read_parquet(src, columns=vocab_cols)
    freeze_development_vocabs(payload, meta=meta, frame=vocab_frame, rebuild=True)
    freeze_pid_vocab(payload, frame=vocab_frame, rebuild=True)
    return payload


def agent_feature_names(_pool: list[str] | None = None) -> list[str]:
    cols = []
    for i in range(1, ALIVE_SLOTS + 1):
        cols.append(f"atk_alive_id_{i}")
        cols.append(f"def_alive_id_{i}")
    return cols


def _seq_ids(text: str, name_to_id: dict[str, int], n: int = ALIVE_SLOTS) -> list[int]:
    ids = []
    for part in str(text).split(","):
        name = part.strip().lower()
        if not name:
            continue
        ids.append(int(name_to_id.get(name, UNK_ID)))
    if len(ids) > n:
        ids = ids[:n]
    return ids + [PAD_ID] * (n - len(ids))


def _attach_alive_sequences(
    out: pd.DataFrame, pool: list[str]
) -> None:
    if "atk_alive_agents" not in out.columns:
        out["atk_alive_agents"] = ""
    if "def_alive_agents" not in out.columns:
        out["def_alive_agents"] = ""
    name_to_id = agent_id_map(pool)
    cats = _id_categories(pool)
    atk_seq = [
        _seq_ids(s, name_to_id) for s in out["atk_alive_agents"].fillna("").astype(str)
    ]
    def_seq = [
        _seq_ids(s, name_to_id) for s in out["def_alive_agents"].fillna("").astype(str)
    ]
    atk_arr = pd.DataFrame(atk_seq, index=out.index)
    def_arr = pd.DataFrame(def_seq, index=out.index)
    for i in range(ALIVE_SLOTS):
        out[f"atk_alive_id_{i + 1}"] = pd.Categorical(atk_arr[i], categories=cats)
        out[f"def_alive_id_{i + 1}"] = pd.Categorical(def_arr[i], categories=cats)


def _weapon_codes(series: pd.Series, mapping: dict[str, int], unk: int) -> list[int]:
    codes: list[int] = []
    for val in series.fillna("").astype(str):
        name = val.strip().lower()
        if not name:
            codes.append(PAD_ID)
        else:
            codes.append(mapping.get(name, unk))
    return codes


def _attach_weapon_sequences(out: pd.DataFrame, pool: list[str]) -> None:
    mapping = weapon_id_map(pool)
    unk = UNK_ID
    cats = _id_categories(pool)
    for side in ("atk", "def"):
        for i in range(1, ALIVE_SLOTS + 1):
            raw = f"{side}_weapon_{i}"
            dest = f"{side}_weapon_id_{i}"
            if raw not in out.columns:
                out[dest] = pd.Categorical([PAD_ID] * len(out), categories=cats)
                continue
            out[dest] = pd.Categorical(_weapon_codes(out[raw], mapping, unk), categories=cats)


def _pid_codes(series: pd.Series, mapping: dict[str, int], unk: int) -> list[int]:
    codes: list[int] = []
    for val in series.fillna("").astype(str):
        pid = val.strip()
        if not pid:
            codes.append(PAD_ID)
        else:
            codes.append(mapping.get(pid, unk))
    return codes


def _attach_pid_sequences(out: pd.DataFrame, pool: list[str]) -> None:
    mapping = pid_id_map(pool)
    unk = UNK_ID
    cats = _id_categories(pool)
    for side in ("atk", "def"):
        for i in range(1, ALIVE_SLOTS + 1):
            raw = f"{side}_pid_{i}"
            dest = f"{side}_pid_id_{i}"
            if raw not in out.columns:
                out[dest] = pd.Categorical([PAD_ID] * len(out), categories=cats)
                continue
            out[dest] = pd.Categorical(_pid_codes(out[raw], mapping, unk), categories=cats)


def pid_feature_names(_pool: list[str] | None = None) -> list[str]:
    cols = []
    for i in range(1, ALIVE_SLOTS + 1):
        cols.append(f"atk_pid_id_{i}")
        cols.append(f"def_pid_id_{i}")
    return cols


def _attach_spike_timer(out: pd.DataFrame) -> None:
    if "spike_ms_left" in out.columns:
        return
    planted = out["planted"].fillna(0).astype(int) == 1
    since = pd.to_numeric(out["replay_ms_since_plant"], errors="coerce").fillna(-1.0)
    left = (float(SPIKE_MS_HINT) - since).clip(lower=0.0)
    out["spike_ms_left"] = np.where(planted, left, -1.0)


def attach_time_and_agents(
    frame: pd.DataFrame,
    *,
    create_manifest: bool = False,
    rebuild_manifest: bool = False,
    rebuild_vocab: bool = False,
    meta_path: Path | None = None,
    manifest_path: Path | None = None,
    agent_path: Path | None = None,
    weapon_path: Path | None = None,
    pid_path: Path | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Attach dates, frozen split roles, and categorical vocabularies.

    Artifact serving passes all five paths so the encoded frame is derived only
    from the artifact. Omitted paths retain the historical shared-export
    behavior used by training commands.
    """
    metadata_file = Path(meta_path) if meta_path is not None else META_PATH
    split_file = Path(manifest_path) if manifest_path is not None else SPLIT_MANIFEST
    meta = load_map_meta(path=meta_path, rebuild=rebuild_manifest)
    meta_small = meta[["map_id", "start_date"]].drop_duplicates("map_id")
    out = frame.merge(meta_small, on="map_id", how="left")
    out["start_date"] = pd.to_datetime(out["start_date"], errors="coerce")
    _attach_spike_timer(out)

    out["tier"] = infer_tier(out)
    out, manifest = attach_split_manifest(
        out,
        split_file,
        create=create_manifest or rebuild_manifest,
        rebuild=rebuild_manifest,
    )
    created = bool(manifest.pop("_created", False))
    pool, weapons = freeze_development_vocabs(
        manifest,
        meta=meta,
        frame=out,
        agent_path=agent_path,
        weapon_path=weapon_path,
        rebuild=rebuild_vocab or created,
    )
    _attach_alive_sequences(out, pool)
    _attach_weapon_sequences(out, weapons)
    pids = freeze_pid_vocab(
        manifest,
        frame=out,
        pid_path=pid_path,
        rebuild=rebuild_vocab,
    )
    if pids or any(
        f"{side}_pid_{i}" in out.columns
        for side in ("atk", "def")
        for i in range(1, ALIVE_SLOTS + 1)
    ):
        _attach_pid_sequences(out, pids)

    manifest_series = pd.DataFrame(manifest["series"])
    dev_series = manifest_series[manifest_series["role"] == DEVELOPMENT]
    locked_series = manifest_series[manifest_series["role"] == LOCKED_REPORT_ONLY]
    n = len(manifest_series)
    info = {
        "split_manifest": str(split_file),
        "map_meta": str(metadata_file),
        "split_manifest_version": int(manifest["schema_version"]),
        "n_folds": int(manifest["n_folds"]),
        "cutoff_date": manifest["cutoff_date"],
        "n_series": int(n),
        "n_series_dev": int(len(dev_series)),
        "n_series_dev_future": int(len(locked_series)),
        "n_series_train": int(len(dev_series)),
        "n_series_test": int(len(locked_series)),
        "agent_pool": pool,
        "agent_ids": agent_id_map(pool),
        "agent_unk_id": UNK_ID,
        "agent_feature_cols": agent_feature_names(pool),
        "weapon_pool": weapons,
        "weapon_ids": weapon_id_map(weapons),
        "weapon_unk_id": UNK_ID,
        "weapon_other_id": UNK_ID,
        "pid_pool": pids,
        "pid_ids": pid_id_map(pids),
        "pid_unk_id": UNK_ID,
        "pid_feature_cols": pid_feature_names(pids),
        "train_date_min": dev_series["start_date"].min() if len(dev_series) else None,
        "train_date_max": dev_series["start_date"].max() if len(dev_series) else None,
        "test_date_min": locked_series["start_date"].min() if len(locked_series) else None,
        "test_date_max": locked_series["start_date"].max() if len(locked_series) else None,
        "holdout_policy": {
            "model_selection": "frozen_manifest_rolling_group_cv",
            "dev_future_split": "locked_report_only; excluded from fitting, calibration, selection, and routine metrics",
            "true_holdout": "future Champions or next harvest; currently empty",
            "vocab": "frozen on first successful split_manifest write from development series; unseen -> UNK",
        },
    }
    return out, info
