"""Per-round compact tensors and causal 20s windows aligned to LightGBM keys.

Shape: ``time × 10 × channels`` (atk slots 1–5, then def slots 1–5).

Training may uniformly subsample at most 32 timestamps per round. OOF / eval
must emit a window for every ``is_main_eval`` grid point of that round.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import (
    ACTION_MS_SCALE,
    ARMOR_SCALE,
    CONTEXT_CHANNELS,
    GRID_MS,
    HP_SCALE,
    KEY_COLS,
    LOADOUT_SCALE,
    MAX_TRAIN_T_PER_ROUND,
    N_CONT_CHANNELS,
    N_PLAYERS,
    N_SLOTS_PER_SIDE,
    OPTIONAL_SLOT_STEMS,
    POS_AGE_SCALE,
    POS_XY_SCALE,
    SCORE_SCALE,
    SLOT_CONT_CHANNELS,
    SPEED_SCALE,
    SPIKE_MS_SCALE,
    WINDOW_FRAMES,
    WINDOW_MS,
)
from .vocab import PAD_ID, UNK_ID, encode_name, vocab_maps


@dataclass
class RoundSequence:
    """One round's compact tensor, keyed like LightGBM snapshots."""

    map_id: str
    round_num: int
    times: np.ndarray  # (T,) milliseconds
    players: np.ndarray  # (T, 10, C) continuous
    agent_ids: np.ndarray  # (T, 10) int
    weapon_ids: np.ndarray  # (T, 10) int
    is_main_eval: np.ndarray  # (T,) bool
    y: np.ndarray  # (T,) float 0/1
    series_id: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def n_times(self) -> int:
        return int(len(self.times))


def _finite(val, default: float = 0.0) -> float:
    try:
        x = float(val)
    except (TypeError, ValueError):
        return default
    if x != x:  # NaN
        return default
    return x


def _norm(val, scale: float) -> float:
    return _finite(val) / scale if scale else 0.0


def _slot_col(frame: pd.DataFrame, side: str, stem: str, slot: int, index) -> object:
    name = f"{side}_{stem}_{slot}"
    if name not in frame.columns:
        return np.nan
    return frame.at[index, name]


def row_player_channels(
    frame: pd.DataFrame,
    index,
    *,
    agent_map: dict[str, int],
    weapon_map: dict[str, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode one snapshot row as (10, C), (10,) agent ids, (10,) weapon ids."""
    cont = np.zeros((N_PLAYERS, N_CONT_CHANNELS), dtype=np.float32)
    agents = np.zeros(N_PLAYERS, dtype=np.int64)
    weapons = np.zeros(N_PLAYERS, dtype=np.int64)
    ctx = {
        "planted": _finite(frame.at[index, "planted"] if "planted" in frame.columns else 0.0),
        "spike_ms_left_norm": _norm(
            frame.at[index, "spike_ms_left"] if "spike_ms_left" in frame.columns else 0.0,
            SPIKE_MS_SCALE,
        ),
        "action_ms_norm": _norm(
            frame.at[index, "action_ms"] if "action_ms" in frame.columns else 0.0,
            ACTION_MS_SCALE,
        ),
        "score_atk_norm": _norm(
            frame.at[index, "score_atk"] if "score_atk" in frame.columns else 0.0,
            SCORE_SCALE,
        ),
        "score_def_norm": _norm(
            frame.at[index, "score_def"] if "score_def" in frame.columns else 0.0,
            SCORE_SCALE,
        ),
    }
    player = 0
    for side in ("atk", "def"):
        for slot in range(1, N_SLOTS_PER_SIDE + 1):
            x = _slot_col(frame, side, "x", slot, index)
            y = _slot_col(frame, side, "y", slot, index)
            alive = 1.0 if np.isfinite(_finite(x, default=float("nan"))) else 0.0
            hp = _slot_col(frame, side, "hp", slot, index)
            armor = _slot_col(frame, side, "armor", slot, index)
            loadout = _slot_col(frame, side, "loadout", slot, index)
            spike = _slot_col(frame, side, "holding_spike", slot, index)
            speed = _slot_col(frame, side, "speed", slot, index)
            fx = _slot_col(frame, side, "facing_x", slot, index)
            fy = _slot_col(frame, side, "facing_y", slot, index)
            age = _slot_col(frame, side, "pos_age", slot, index)
            values = [
                alive,
                _norm(hp, HP_SCALE),
                _norm(armor, ARMOR_SCALE),
                _norm(loadout, LOADOUT_SCALE),
                _finite(spike),
                _norm(x, POS_XY_SCALE),
                _norm(y, POS_XY_SCALE),
                _norm(speed, SPEED_SCALE),
                _finite(fx),
                _finite(fy),
                _norm(age, POS_AGE_SCALE),
                ctx["planted"],
                ctx["spike_ms_left_norm"],
                ctx["action_ms_norm"],
                ctx["score_atk_norm"],
                ctx["score_def_norm"],
            ]
            cont[player] = np.asarray(values, dtype=np.float32)
            agent_raw = _slot_col(frame, side, "alive_id", slot, index)
            weapon_raw = _slot_col(frame, side, "weapon_id", slot, index)
            agent_name = _slot_col(frame, side, "agent", slot, index)
            weapon_name = _slot_col(frame, side, "weapon", slot, index)
            if pd.notna(agent_raw) and not isinstance(agent_raw, str):
                code = int(agent_raw)
                agents[player] = code if code >= 0 else UNK_ID
            else:
                agents[player] = encode_name(None if pd.isna(agent_name) else str(agent_name), agent_map)
            if pd.notna(weapon_raw) and not isinstance(weapon_raw, str):
                code = int(weapon_raw)
                weapons[player] = code if code >= 0 else UNK_ID
            else:
                weapons[player] = encode_name(
                    None if pd.isna(weapon_name) else str(weapon_name), weapon_map
                )
            player += 1
    return cont, agents, weapons


def round_sequence_from_frame(
    round_rows: pd.DataFrame,
    *,
    agent_map: dict[str, int] | None = None,
    weapon_map: dict[str, int] | None = None,
) -> RoundSequence:
    if round_rows.empty:
        raise ValueError("round_rows is empty")
    work = round_rows.sort_values("t")
    if agent_map is None or weapon_map is None:
        am, wm = vocab_maps()
        agent_map = agent_map or am
        weapon_map = weapon_map or wm
    times = work["t"].to_numpy(dtype=np.float64)
    n = len(work)
    players = np.zeros((n, N_PLAYERS, N_CONT_CHANNELS), dtype=np.float32)
    agent_ids = np.zeros((n, N_PLAYERS), dtype=np.int64)
    weapon_ids = np.zeros((n, N_PLAYERS), dtype=np.int64)
    for i, idx in enumerate(work.index):
        players[i], agent_ids[i], weapon_ids[i] = row_player_channels(
            work, idx, agent_map=agent_map, weapon_map=weapon_map
        )
    main = (
        work["is_main_eval"].to_numpy(dtype=bool)
        if "is_main_eval" in work.columns
        else np.ones(n, dtype=bool)
    )
    y = work["y"].to_numpy(dtype=np.float64) if "y" in work.columns else np.zeros(n)
    first = work.iloc[0]
    return RoundSequence(
        map_id=str(first["map_id"]),
        round_num=int(first["round_num"]),
        times=times,
        players=players,
        agent_ids=agent_ids,
        weapon_ids=weapon_ids,
        is_main_eval=main,
        y=y,
        series_id=str(first["series_id"]) if "series_id" in work.columns else "",
    )


def group_round_sequences(
    frame: pd.DataFrame,
    *,
    agent_map: dict[str, int] | None = None,
    weapon_map: dict[str, int] | None = None,
) -> list[RoundSequence]:
    needed = {"map_id", "round_num", "t"}
    missing = needed - set(frame.columns)
    if missing:
        raise ValueError(f"frame missing {sorted(missing)}")
    if agent_map is None or weapon_map is None:
        am, wm = vocab_maps()
        agent_map = agent_map or am
        weapon_map = weapon_map or wm
    out: list[RoundSequence] = []
    for (_, _), part in frame.groupby(["map_id", "round_num"], sort=False):
        out.append(round_sequence_from_frame(part, agent_map=agent_map, weapon_map=weapon_map))
    return out


def window_anchor_times(query_t: float) -> np.ndarray:
    """Inclusive [query_t - WINDOW_MS, query_t] at GRID_MS."""
    offsets = np.arange(WINDOW_FRAMES - 1, -1, -1, dtype=np.float64) * float(GRID_MS)
    return float(query_t) - offsets


def causal_window(
    times: np.ndarray,
    players: np.ndarray,
    agent_ids: np.ndarray,
    weapon_ids: np.ndarray,
    query_t: float,
    *,
    window_ms: int = WINDOW_MS,
    n_frames: int = WINDOW_FRAMES,
    grid_ms: int = GRID_MS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a causal window ending at ``query_t``.

    Returns ``(anchor_times, players_w, agent_w, weapon_w, valid_mask)``.
    Frames with no past observation are zero-padded (PAD ids). Future frames
    relative to ``query_t`` are never read.
    """
    times = np.asarray(times, dtype=np.float64)
    anchors = float(query_t) - np.arange(n_frames - 1, -1, -1, dtype=np.float64) * float(grid_ms)
    c = players.shape[-1]
    n_players = players.shape[1]
    out_p = np.zeros((n_frames, n_players, c), dtype=players.dtype)
    out_a = np.full((n_frames, n_players), PAD_ID, dtype=agent_ids.dtype)
    out_w = np.full((n_frames, n_players), PAD_ID, dtype=weapon_ids.dtype)
    valid = np.zeros(n_frames, dtype=bool)
    if len(times) == 0:
        return anchors, out_p, out_a, out_w, valid
    past = times <= float(query_t) + 1e-6
    past_t = times[past]
    past_p = players[past]
    past_a = agent_ids[past]
    past_w = weapon_ids[past]
    if len(past_t) == 0:
        return anchors, out_p, out_a, out_w, valid
    # last index with time <= anchor, and never after query_t (already filtered)
    for i, anchor in enumerate(anchors):
        if anchor > float(query_t) + 1e-6:
            continue
        j = int(np.searchsorted(past_t, anchor, side="right") - 1)
        if j < 0:
            continue
        out_p[i] = past_p[j]
        out_a[i] = past_a[j]
        out_w[i] = past_w[j]
        valid[i] = True
    return anchors, out_p, out_a, out_w, valid


def subsample_train_indices(n_main: int, max_times: int = MAX_TRAIN_T_PER_ROUND) -> np.ndarray:
    """Uniform subsample along the round. At most ``max_times`` main-eval points."""
    if n_main <= 0:
        return np.array([], dtype=int)
    if n_main <= max_times:
        return np.arange(n_main, dtype=int)
    return np.unique(np.linspace(0, n_main - 1, max_times).round().astype(int))


def train_time_indices(seq: RoundSequence, max_times: int = MAX_TRAIN_T_PER_ROUND) -> np.ndarray:
    main = np.flatnonzero(seq.is_main_eval)
    pick = subsample_train_indices(len(main), max_times=max_times)
    return main[pick]


def oof_time_indices(seq: RoundSequence) -> np.ndarray:
    """Every ``is_main_eval`` timestamp; no subsample."""
    return np.flatnonzero(seq.is_main_eval)


def windows_for_indices(
    seq: RoundSequence,
    indices: np.ndarray,
) -> dict[str, np.ndarray]:
    n = len(indices)
    p = np.zeros((n, WINDOW_FRAMES, N_PLAYERS, seq.players.shape[-1]), dtype=seq.players.dtype)
    a = np.zeros((n, WINDOW_FRAMES, N_PLAYERS), dtype=seq.agent_ids.dtype)
    w = np.zeros((n, WINDOW_FRAMES, N_PLAYERS), dtype=seq.weapon_ids.dtype)
    valid = np.zeros((n, WINDOW_FRAMES), dtype=bool)
    y = np.zeros(n, dtype=np.float64)
    keys_t = np.zeros(n, dtype=np.float64)
    for i, idx in enumerate(np.asarray(indices, dtype=int)):
        query = float(seq.times[idx])
        _, p[i], a[i], w[i], valid[i] = causal_window(
            seq.times, seq.players, seq.agent_ids, seq.weapon_ids, query
        )
        y[i] = float(seq.y[idx])
        keys_t[i] = query
    return {
        "players": p,
        "agent_ids": a,
        "weapon_ids": w,
        "valid": valid,
        "y": y,
        "t": keys_t,
        "map_id": np.array([seq.map_id] * n),
        "round_num": np.full(n, seq.round_num),
        "series_id": np.array([seq.series_id] * n),
    }


def keys_frame(batch: dict[str, np.ndarray]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "map_id": batch["map_id"],
            "round_num": batch["round_num"],
            "t": batch["t"],
            "series_id": batch.get("series_id", np.array([""] * len(batch["t"]))),
        }
    )


def synthetic_round(
    *,
    n_times: int = 40,
    map_id: str = "syn-m1",
    round_num: int = 1,
    start_t: float = 30_000.0,
    step_ms: float = GRID_MS,
    y: float = 1.0,
    seed: int = 0,
    main_eval: np.ndarray | None = None,
) -> RoundSequence:
    rng = np.random.default_rng(seed)
    times = start_t + np.arange(n_times) * step_ms
    players = rng.normal(size=(n_times, N_PLAYERS, N_CONT_CHANNELS)).astype(np.float32)
    players[:, :, 0] = 1.0
    # inject a time-index channel so causality tests can see leaks
    for t_i in range(n_times):
        players[t_i, :, 1] = float(t_i)
    agent_ids = rng.integers(0, 8, size=(n_times, N_PLAYERS), dtype=np.int64)
    weapon_ids = rng.integers(0, 6, size=(n_times, N_PLAYERS), dtype=np.int64)
    if main_eval is None:
        main = np.ones(n_times, dtype=bool)
    else:
        main = np.asarray(main_eval, dtype=bool)
    return RoundSequence(
        map_id=map_id,
        round_num=round_num,
        times=times.astype(np.float64),
        players=players,
        agent_ids=agent_ids,
        weapon_ids=weapon_ids,
        is_main_eval=main,
        y=np.full(n_times, y, dtype=np.float64),
        series_id="syn-s1",
        extra={"channel_names": SLOT_CONT_CHANNELS + CONTEXT_CHANNELS},
    )


def _col_float(frame: pd.DataFrame, name: str, n: int) -> np.ndarray:
    if name not in frame.columns:
        return np.full(n, np.nan, dtype=np.float64)
    return pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=np.float64)


def _col_ids(frame: pd.DataFrame, name: str, n: int) -> np.ndarray | None:
    if name not in frame.columns:
        return None
    raw = pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=np.float64)
    out = np.where(np.isfinite(raw), raw, UNK_ID).astype(np.int64)
    out[out < 0] = UNK_ID
    return out


def _encode_names(series: pd.Series, mapping: dict[str, int], n: int) -> np.ndarray:
    values = series.fillna("").astype(str).to_numpy()
    out = np.full(n, PAD_ID, dtype=np.int64)
    for i, raw in enumerate(values):
        name = str(raw).strip().lower()
        if not name or name in {"nan", "none", "<na>"}:
            continue
        out[i] = int(mapping.get(name, UNK_ID))
    return out


def _csv_slot_ids(series: pd.Series, mapping: dict[str, int], n_rows: int) -> np.ndarray:
    out = np.full((n_rows, N_SLOTS_PER_SIDE), PAD_ID, dtype=np.int64)
    values = series.fillna("").astype(str).to_numpy()
    for i, raw in enumerate(values):
        if not raw:
            continue
        slot = 0
        for part in str(raw).split(","):
            if slot >= N_SLOTS_PER_SIDE:
                break
            name = part.strip().lower()
            if not name:
                continue
            out[i, slot] = int(mapping.get(name, UNK_ID))
            slot += 1
    return out


def encode_frame_arrays(
    frame: pd.DataFrame,
    *,
    agent_map: dict[str, int],
    weapon_map: dict[str, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized (N, 10, C) / (N, 10) / (N, 10). Matches ``row_player_channels``."""
    n = len(frame)
    cont = np.zeros((n, N_PLAYERS, N_CONT_CHANNELS), dtype=np.float32)
    agents = np.full((n, N_PLAYERS), PAD_ID, dtype=np.int64)
    weapons = np.full((n, N_PLAYERS), PAD_ID, dtype=np.int64)
    planted = np.nan_to_num(_col_float(frame, "planted", n), nan=0.0)
    spike = np.nan_to_num(_col_float(frame, "spike_ms_left", n), nan=0.0) / SPIKE_MS_SCALE
    action = np.nan_to_num(_col_float(frame, "action_ms", n), nan=0.0) / ACTION_MS_SCALE
    score_atk = np.nan_to_num(_col_float(frame, "score_atk", n), nan=0.0) / SCORE_SCALE
    score_def = np.nan_to_num(_col_float(frame, "score_def", n), nan=0.0) / SCORE_SCALE
    csv_agents: dict[str, np.ndarray] = {}
    for side in ("atk", "def"):
        col = f"{side}_alive_agents"
        if col in frame.columns:
            csv_agents[side] = _csv_slot_ids(frame[col], agent_map, n)
    player = 0
    for side in ("atk", "def"):
        for slot in range(1, N_SLOTS_PER_SIDE + 1):
            x = _col_float(frame, f"{side}_x_{slot}", n)
            y = _col_float(frame, f"{side}_y_{slot}", n)
            alive = np.isfinite(x).astype(np.float64)
            hp = np.nan_to_num(_col_float(frame, f"{side}_hp_{slot}", n), nan=0.0) / HP_SCALE
            armor = np.nan_to_num(_col_float(frame, f"{side}_armor_{slot}", n), nan=0.0) / ARMOR_SCALE
            loadout = np.nan_to_num(_col_float(frame, f"{side}_loadout_{slot}", n), nan=0.0) / LOADOUT_SCALE
            spike_h = np.nan_to_num(_col_float(frame, f"{side}_holding_spike_{slot}", n), nan=0.0)
            speed = np.nan_to_num(_col_float(frame, f"{side}_speed_{slot}", n), nan=0.0) / SPEED_SCALE
            fx = np.nan_to_num(_col_float(frame, f"{side}_facing_x_{slot}", n), nan=0.0)
            fy = np.nan_to_num(_col_float(frame, f"{side}_facing_y_{slot}", n), nan=0.0)
            age = np.nan_to_num(_col_float(frame, f"{side}_pos_age_{slot}", n), nan=0.0) / POS_AGE_SCALE
            cont[:, player, 0] = alive.astype(np.float32)
            cont[:, player, 1] = hp.astype(np.float32)
            cont[:, player, 2] = armor.astype(np.float32)
            cont[:, player, 3] = loadout.astype(np.float32)
            cont[:, player, 4] = spike_h.astype(np.float32)
            cont[:, player, 5] = (np.nan_to_num(x, nan=0.0) / POS_XY_SCALE).astype(np.float32)
            cont[:, player, 6] = (np.nan_to_num(y, nan=0.0) / POS_XY_SCALE).astype(np.float32)
            cont[:, player, 7] = speed.astype(np.float32)
            cont[:, player, 8] = fx.astype(np.float32)
            cont[:, player, 9] = fy.astype(np.float32)
            cont[:, player, 10] = age.astype(np.float32)
            cont[:, player, 11] = planted.astype(np.float32)
            cont[:, player, 12] = spike.astype(np.float32)
            cont[:, player, 13] = action.astype(np.float32)
            cont[:, player, 14] = score_atk.astype(np.float32)
            cont[:, player, 15] = score_def.astype(np.float32)
            ids = _col_ids(frame, f"{side}_alive_id_{slot}", n)
            if ids is not None:
                agents[:, player] = ids
            elif side in csv_agents:
                agents[:, player] = csv_agents[side][:, slot - 1]
            elif f"{side}_agent_{slot}" in frame.columns:
                agents[:, player] = _encode_names(frame[f"{side}_agent_{slot}"], agent_map, n)
            w_ids = _col_ids(frame, f"{side}_weapon_id_{slot}", n)
            if w_ids is not None:
                weapons[:, player] = w_ids
            elif f"{side}_weapon_{slot}" in frame.columns:
                weapons[:, player] = _encode_names(frame[f"{side}_weapon_{slot}"], weapon_map, n)
            player += 1
    return cont, agents, weapons


def causal_gather_indices(
    times: np.ndarray,
    queries: np.ndarray,
    *,
    n_frames: int = WINDOW_FRAMES,
    grid_ms: int = GRID_MS,
) -> np.ndarray:
    """For each query, 21 causal indices into ``times``. Missing frames are -1."""
    times = np.asarray(times, dtype=np.float64)
    queries = np.asarray(queries, dtype=np.float64)
    offsets = np.arange(n_frames - 1, -1, -1, dtype=np.float64) * float(grid_ms)
    anchors = queries[:, None] - offsets
    if len(times) == 0:
        return np.full((len(queries), n_frames), -1, dtype=np.int32)
    idx = np.searchsorted(times, anchors, side="right") - 1
    future = anchors > queries[:, None] + 1e-6
    idx[future | (idx < 0)] = -1
    return idx.astype(np.int32)


@dataclass
class RoundCache:
    map_id: str
    round_num: int
    times: np.ndarray
    players: np.ndarray
    agent_ids: np.ndarray
    weapon_ids: np.ndarray


@dataclass
class SnapshotCache:
    """Per-row causal gather into per-round compact tensors."""

    rounds: list[RoundCache]
    row_round: np.ndarray
    gather: np.ndarray
    y: np.ndarray
    weights: np.ndarray

    @property
    def n_rows(self) -> int:
        return int(len(self.y))

    def windows(self, rows: np.ndarray) -> dict[str, np.ndarray]:
        rows = np.asarray(rows, dtype=int)
        n = len(rows)
        p = np.zeros((n, WINDOW_FRAMES, N_PLAYERS, N_CONT_CHANNELS), dtype=np.float32)
        a = np.full((n, WINDOW_FRAMES, N_PLAYERS), PAD_ID, dtype=np.int64)
        w = np.full((n, WINDOW_FRAMES, N_PLAYERS), PAD_ID, dtype=np.int64)
        valid = np.zeros((n, WINDOW_FRAMES), dtype=bool)
        if n == 0:
            return {
                "players": p,
                "agent_ids": a,
                "weapon_ids": w,
                "valid": valid,
                "y": np.zeros(0, dtype=np.float64),
                "weight": np.zeros(0, dtype=np.float64),
            }
        rids = self.row_round[rows]
        for rid in np.unique(rids):
            sel = np.flatnonzero(rids == rid)
            gi = self.gather[rows[sel]]
            cache = self.rounds[int(rid)]
            pad_p = np.concatenate(
                [np.zeros((1,) + cache.players.shape[1:], dtype=cache.players.dtype), cache.players],
                axis=0,
            )
            pad_a = np.concatenate(
                [np.full((1,) + cache.agent_ids.shape[1:], PAD_ID, dtype=cache.agent_ids.dtype), cache.agent_ids],
                axis=0,
            )
            pad_w = np.concatenate(
                [
                    np.full((1,) + cache.weapon_ids.shape[1:], PAD_ID, dtype=cache.weapon_ids.dtype),
                    cache.weapon_ids,
                ],
                axis=0,
            )
            p[sel] = pad_p[gi + 1]
            a[sel] = pad_a[gi + 1]
            w[sel] = pad_w[gi + 1]
            valid[sel] = gi >= 0
        return {
            "players": p,
            "agent_ids": a,
            "weapon_ids": w,
            "valid": valid,
            "y": self.y[rows],
            "weight": self.weights[rows],
        }


def snapshot_cache_from_frame(
    frame: pd.DataFrame,
    *,
    agent_map: dict[str, int] | None = None,
    weapon_map: dict[str, int] | None = None,
) -> SnapshotCache:
    if agent_map is None or weapon_map is None:
        am, wm = vocab_maps()
        agent_map = agent_map or am
        weapon_map = weapon_map or wm
    work = frame.reset_index(drop=True)
    players, agents, weapons = encode_frame_arrays(work, agent_map=agent_map, weapon_map=weapon_map)
    times = work["t"].to_numpy(dtype=np.float64)
    y = work["y"].to_numpy(dtype=np.float64) if "y" in work.columns else np.zeros(len(work))
    if "train_weight" in work.columns:
        weights = pd.to_numeric(work["train_weight"], errors="coerce").fillna(1.0).to_numpy(dtype=np.float64)
    else:
        weights = np.ones(len(work), dtype=np.float64)
    n = len(work)
    row_round = np.empty(n, dtype=np.int32)
    gather = np.full((n, WINDOW_FRAMES), -1, dtype=np.int32)
    rounds: list[RoundCache] = []
    map_ids = work["map_id"].astype(str).to_numpy()
    round_nums = work["round_num"].to_numpy()
    rid = 0
    n_groups = work.groupby(["map_id", "round_num"], sort=False).ngroups
    print(f"building round cache n_rows={n} n_rounds={n_groups}", flush=True)
    for (_mid, _rn), part in work.groupby(["map_id", "round_num"], sort=False):
        idx = part.index.to_numpy()
        order = np.argsort(times[idx], kind="mergesort")
        idx = idx[order]
        local_t = times[idx]
        cache = RoundCache(
            map_id=str(map_ids[idx[0]]),
            round_num=int(round_nums[idx[0]]),
            times=local_t,
            players=players[idx],
            agent_ids=agents[idx],
            weapon_ids=weapons[idx],
        )
        gather[idx] = causal_gather_indices(local_t, local_t)
        row_round[idx] = rid
        rounds.append(cache)
        rid += 1
    return SnapshotCache(rounds=rounds, row_round=row_round, gather=gather, y=y, weights=weights)


def snapshot_cache_from_sequences(sequences: list[RoundSequence], frame: pd.DataFrame) -> SnapshotCache:
    keyed = {(seq.map_id, int(seq.round_num)): seq for seq in sequences}
    work = frame.reset_index(drop=True)
    n = len(work)
    times_all = work["t"].to_numpy(dtype=np.float64)
    y = work["y"].to_numpy(dtype=np.float64) if "y" in work.columns else np.zeros(n)
    if "train_weight" in work.columns:
        weights = pd.to_numeric(work["train_weight"], errors="coerce").fillna(1.0).to_numpy(dtype=np.float64)
    else:
        weights = np.ones(n, dtype=np.float64)
    row_round = np.empty(n, dtype=np.int32)
    gather = np.full((n, WINDOW_FRAMES), -1, dtype=np.int32)
    rounds: list[RoundCache] = []
    rid = 0
    for (mid, rn), part in work.groupby(["map_id", "round_num"], sort=False):
        seq = keyed.get((str(mid), int(rn)))
        if seq is None:
            raise KeyError(f"no sequence for {(mid, rn)}")
        idx = part.index.to_numpy()
        queries = times_all[idx]
        gi = causal_gather_indices(seq.times, queries)
        cache = RoundCache(
            map_id=seq.map_id,
            round_num=int(seq.round_num),
            times=seq.times,
            players=seq.players,
            agent_ids=seq.agent_ids,
            weapon_ids=seq.weapon_ids,
        )
        gather[idx] = gi
        row_round[idx] = rid
        rounds.append(cache)
        rid += 1
    return SnapshotCache(rounds=rounds, row_round=row_round, gather=gather, y=y, weights=weights)


def subsample_rows_by_round(
    frame: pd.DataFrame,
    rows: np.ndarray,
    max_times: int = MAX_TRAIN_T_PER_ROUND,
) -> np.ndarray:
    rows = np.asarray(rows, dtype=int)
    if len(rows) == 0:
        return rows
    map_ids = frame["map_id"].astype(str).to_numpy()[rows]
    round_nums = frame["round_num"].to_numpy()[rows]
    keys = pd.Series(list(zip(map_ids, round_nums)))
    kept: list[np.ndarray] = []
    for _, part in pd.DataFrame({"r": rows, "k": keys}).groupby("k", sort=False):
        rr = part["r"].to_numpy(dtype=int)
        pick = subsample_train_indices(len(rr), max_times=max_times)
        kept.append(rr[pick])
    return np.concatenate(kept) if kept else rows[:0]


__all__ = [
    "RoundCache",
    "RoundSequence",
    "SnapshotCache",
    "causal_gather_indices",
    "causal_window",
    "encode_frame_arrays",
    "group_round_sequences",
    "keys_frame",
    "oof_time_indices",
    "round_sequence_from_frame",
    "snapshot_cache_from_frame",
    "snapshot_cache_from_sequences",
    "subsample_rows_by_round",
    "subsample_train_indices",
    "synthetic_round",
    "train_time_indices",
    "window_anchor_times",
    "windows_for_indices",
    "KEY_COLS",
    "OPTIONAL_SLOT_STEMS",
    "WINDOW_FRAMES",
    "WINDOW_MS",
]
