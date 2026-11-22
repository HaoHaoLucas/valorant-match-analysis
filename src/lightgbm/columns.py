from __future__ import annotations

import os
from pathlib import Path

try:
    from .ability_cd import cd_feature_names
except ImportError:
    from ability_cd import cd_feature_names

HERE = Path(__file__).resolve().parent
ROOT = (
    Path(os.environ["VLR_DATA_ROOT"]).resolve()
    if os.environ.get("VLR_DATA_ROOT")
    else HERE.parents[1]
)
OUT_DIR = ROOT / "exports" / "winprob" / "lightgbm"
PARQUET = OUT_DIR / "snapshots.parquet"


def resolve_parquet() -> Path:
    """Prefer a finished snapshots.parquet.tmp if dest replace was blocked (Windows locks)."""
    tmp = PARQUET.with_suffix(".parquet.tmp")
    if tmp.exists() and tmp.stat().st_size > 1_000_000:
        return tmp
    return PARQUET


SPLIT_MANIFEST = OUT_DIR / "split_manifest.json"
HOLDOUT_MANIFEST = OUT_DIR / "holdout_manifest.jsonl"
AGENT_POOL_PATH = OUT_DIR / "agent_pool.json"
WEAPON_POOL_PATH = OUT_DIR / "weapon_pool.json"
PID_POOL_PATH = OUT_DIR / "pid_pool.json"
MODELS_DIR = OUT_DIR / "models"
PLOTS_DIR = OUT_DIR / "plots"
OOF_DIR = OUT_DIR / "oof"
MIX_COMPARISON_PATH = OUT_DIR / "mix_comparison.json"
HONEST_BASELINE_PATH = OUT_DIR / "honest_baseline.json"
FEATURE_SCHEMA_VERSION = 4
ENHANCED_ABLATION_PATH = OUT_DIR / "enhanced_ablation.json"
ENHANCED_SEARCH_PATH = OUT_DIR / "enhanced_search.json"
ENHANCED_METRICS_PATH = OUT_DIR / "enhanced.json"
L3PLUS_METRICS_PATH = OUT_DIR / "l3plus.json"
SCOREPLUS_METRICS_PATH = OUT_DIR / "scoreplus.json"
TEAM_PRIOR_METRICS_PATH = OUT_DIR / "team_prior.json"
PID_SLOTS_METRICS_PATH = OUT_DIR / "pid_slots.json"
HONEST_L3_NESTED_VCT_BRIER = 0.16010
ENHANCED_NESTED_VCT_BRIER = 0.15951
L3PLUS_NESTED_VCT_BRIER = 0.15928
FROZEN_L3PLUS_SPEC = {
    "num_leaves": 31,
    "min_data_in_leaf": 100,
    "learning_rate": 0.03,
    "feature_fraction": 0.7,
}

ID_COLS = [
    "event_name",
    "split",
    "tier",
    "circuit",
    "series_id",
    "map_id",
    "round_num",
    "t",
    "y",
    "sample_kind",
    "is_event",
    "event_type",
    "is_main_eval",
    "is_terminal",
    "train_weight",
]

L1 = [
    "atk_alive",
    "def_alive",
    "alive_diff",
    "atk_hp_sum",
    "def_hp_sum",
    "atk_hp_min",
    "def_hp_min",
    "atk_armor_n",
    "def_armor_n",
    "planted",
    "replay_ms_since_plant",
    "spike_ms_left",
    "action_ms",
]


def _slot_ids(stem: str) -> list[str]:
    cols: list[str] = []
    for i in range(1, 6):
        cols.append(f"atk_{stem}_{i}")
        cols.append(f"def_{stem}_{i}")
    return cols


def _slot_xy() -> list[str]:
    cols: list[str] = []
    for side in ("atk", "def"):
        for i in range(1, 6):
            cols.append(f"{side}_x_{i}")
            cols.append(f"{side}_y_{i}")
    return cols


WEAPON_ID_COLS = _slot_ids("weapon_id")
POS_COLS = _slot_xy()
AGENT_ID_COLS = _slot_ids("alive_id")

# Phase 3 per-slot increments. Dead / empty slots:
#   vitality (hp, armor, loadout, holding_spike) → 0
#   motion (speed, facing_x, facing_y, pos_age) → NaN
#   geometry (dist_site_min, dist_spike) → NaN
#   abilities (smoke/flash/recon_charges) → 0
# Agent identity stays in the slot. Sites are frozen map geometry, never this-map plants.
SLOT_GROUP_STEMS: dict[str, tuple[str, ...]] = {
    "vitality": ("hp", "armor", "loadout", "holding_spike"),
    "motion": ("speed", "facing_x", "facing_y", "pos_age"),
    "geometry": ("dist_site_min", "dist_spike"),
    "abilities": ("smoke_charges", "flash_charges", "recon_charges"),
}
SLOT_GROUP_ORDER = ("vitality", "motion", "geometry", "abilities")


def slot_group_cols(group: str) -> list[str]:
    stems = SLOT_GROUP_STEMS[group]
    cols: list[str] = []
    for stem in stems:
        cols.extend(_slot_ids(stem))
    return cols


def slot_increment_cols(groups: list[str] | tuple[str, ...] | None = None) -> list[str]:
    if groups is None:
        groups = SLOT_GROUP_ORDER
    cols: list[str] = []
    seen: set[str] = set()
    for group in groups:
        for col in slot_group_cols(group):
            if col not in seen:
                cols.append(col)
                seen.add(col)
    return cols


SLOT_INCREMENT_COLS = slot_increment_cols()

POS_CONTEXT = [
    "atk_cx",
    "atk_cy",
    "def_cx",
    "def_cy",
    "atk_spread",
    "def_spread",
    "atk_min_dist_to_site",
    "def_min_dist_to_site",
    "atk_min_dist_to_atk_spawn",
    "atk_min_dist_to_def_spawn",
    "def_min_dist_to_atk_spawn",
    "def_min_dist_to_def_spawn",
    "atk_speed_mean",
    "def_speed_mean",
    "atk_push",
    "def_push",
    "atk_facing_site",
    "def_facing_site",
    "atk_pos_age_max",
    "def_pos_age_max",
    "nearest_enemy_dist",
]

L2 = [
    "atk_loadout_sum",
    "def_loadout_sum",
    "loadout_diff",
    *WEAPON_ID_COLS,
    "score_atk",
    "score_def",
    *POS_COLS,
    *POS_CONTEXT,
    "plant_x",
    "plant_y",
    "atk_min_dist_to_plant",
    "def_min_dist_to_plant",
    "map",
]

L3_EVENTS = [
    "ms_since_kill_atk",
    "ms_since_kill_def",
    "ms_since_damage_atk",
    "ms_since_damage_def",
    "last_kill_side",
    "trade_2s",
    "kills_3s_atk",
    "kills_3s_def",
    "kills_5s_atk",
    "kills_5s_def",
    "kills_10s_atk",
    "kills_10s_def",
    "damage_5s_atk",
    "damage_5s_def",
    "first_contact_ms",
    "atk_hp_drop_5s",
    "def_hp_drop_5s",
]

L3_BASE = [
    *L3_EVENTS,
    *cd_feature_names(),
]
L3 = L3_BASE

# Cheap L3+ extras already in parquet; independent of slot-increment / enhanced_cols().
L3PLUS_EXTRA = [
    "is_pistol",
    "is_anti_eco",
    "ability_5s",
    "ms_since_ability",
]

# Train-time only; derived from parquet score_* / round_num. Not written into snapshots.
SCOREPLUS_EXTRA = [
    "score_diff",
    "is_ot",
    "atk_match_point",
    "def_match_point",
]

# Train-time catalog join; integer ids, UNK=1. Not written into snapshots.
TEAM_PRIOR_COLS = [
    "atk_team",
    "def_team",
]

# Schema 4 parquet: map-so-far K/D + raw slot pid. pid_id categoricals are train-time.
WAVE2_TEAM_KD_COLS = [
    "atk_map_kills",
    "def_map_kills",
    "atk_map_deaths",
    "def_map_deaths",
]
WAVE2_SLOT_PID_COLS = _slot_ids("pid")
WAVE2_SLOT_ROUND_KILLS_COLS = _slot_ids("round_kills")
WAVE2_SLOT_MAP_KILLS_COLS = _slot_ids("map_kills")
WAVE2_FORM_COLS = (
    WAVE2_TEAM_KD_COLS
    + WAVE2_SLOT_PID_COLS
    + WAVE2_SLOT_ROUND_KILLS_COLS
    + WAVE2_SLOT_MAP_KILLS_COLS
)
PID_ID_COLS = _slot_ids("pid_id")


def l1l2_cols(agent_cols: list[str] | None = None) -> list[str]:
    cols = list(L1 + L2)
    extra = agent_cols if agent_cols is not None else list(AGENT_ID_COLS)
    for col in extra:
        if col not in cols:
            cols.append(col)
    return cols


def l3_with_agents(agent_cols: list[str]) -> list[str]:
    return L3_BASE + [c for c in agent_cols if c not in L1 + L2 and c not in AGENT_ID_COLS]


def enhanced_cols(l3_cols: list[str], groups: list[str] | tuple[str, ...] | None = None) -> list[str]:
    cols = list(l3_cols)
    for col in slot_increment_cols(groups):
        if col not in cols:
            cols.append(col)
    return cols


def l3plus_cols(l3_cols: list[str]) -> list[str]:
    cols = list(l3_cols)
    seen = set(cols)
    for col in L3PLUS_EXTRA:
        if col not in seen:
            cols.append(col)
            seen.add(col)
    return cols


def scoreplus_cols(l3_cols: list[str]) -> list[str]:
    cols = l3plus_cols(l3_cols)
    seen = set(cols)
    for col in SCOREPLUS_EXTRA:
        if col not in seen:
            cols.append(col)
            seen.add(col)
    return cols


def team_prior_cols(l3_cols: list[str]) -> list[str]:
    cols = l3plus_cols(l3_cols)
    seen = set(cols)
    for col in TEAM_PRIOR_COLS:
        if col not in seen:
            cols.append(col)
            seen.add(col)
    return cols


def pid_slots_cols(l3_cols: list[str]) -> list[str]:
    """L3+ plus 10 slot pid categoricals. Agent alive_id columns stay (from l3_cols)."""
    cols = l3plus_cols(l3_cols)
    seen = set(cols)
    for col in PID_ID_COLS:
        if col not in seen:
            cols.append(col)
            seen.add(col)
    return cols
