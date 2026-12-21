"""Phase 4/5 sequence + fusion constants. Full TCN/GRU training is GPU-tagged."""

from __future__ import annotations

from pathlib import Path

from lightgbm.columns import AGENT_POOL_PATH, HOLDOUT_MANIFEST, OUT_DIR, WEAPON_POOL_PATH
from lightgbm.constants import ALIVE_SLOTS, GRID_MS
from lightgbm.splits import INNER_ES_NO_TAIL_ROUNDS, INNER_ES_TAIL_FRAC

WINDOW_MS = 20_000
WINDOW_FRAMES = WINDOW_MS // GRID_MS + 1  # inclusive [t-20s, t] at 1s grid → 21
MAX_TRAIN_T_PER_ROUND = 32
N_PLAYERS = ALIVE_SLOTS * 2  # atk 1–5 then def 1–5, same slot order as LightGBM
N_SLOTS_PER_SIDE = ALIVE_SLOTS

SET_DIM = 64
TENSOR_SCHEMA_VERSION = 5
TEAM_SET_DIM = SET_DIM * 2 + 6  # two masked means, counts, difference, HP totals, loadout difference
TCN_HIDDEN = 128
TCN_KERNEL = 3
TCN_DILATIONS = (1, 2)
TCN_N_LAYERS = len(TCN_DILATIONS)
FULL_TCN_DILATIONS = (1, 2, 3, 4)
MAP_NAMES = ("abyss", "ascent", "bind", "breeze", "fracture", "haven",
             "lotus", "pearl", "split", "summit", "sunset")
GRU_HIDDEN = 128
EMBED_DIM = 16
PARAM_BUDGET = 2_000_000

FUSION_C = 1.0
BOOTSTRAP_N = 1000
BOOTSTRAP_SEED = 42
FUSION_OOF_MIN_FOLD = 2
COMPLEXITY_NOTE_BRIER = 0.0005  # documentation only; not a deploy veto

CPU_SMOKE_BATCH = 4
CPU_SMOKE_WINDOWS_PER_FOLD_CAP = 50_000
FULL_TRAIN_REQUIRES_GPU = True
FULL_TRAIN_NOTE = (
    "Full Set-Encoder+TCN / GRU training is GPU-tagged. "
    "Without CUDA, mode='full' is refused; use mode='cpu_fold' (≤50k windows/fold). "
    "Smoke/cpu_fold metrics must set gpu_smoke=true and are not a deploy decision "
    "unless fusion CI still clearly prefers the tree."
)

NN_MAX_EPOCHS = 20
NN_MIN_EPOCHS = 1
NN_PATIENCE = 6
RESIDUAL_MIN_EPOCHS = 3
RESIDUAL_BOUND = 0.5
RESIDUAL_MLP_HIDDEN = 64
RESIDUAL_L3_HIDDEN = 64
NN_NO_TAIL_EPOCHS = 12
NN_BATCH_SIZE = 256
NN_LR = 3e-4
NN_WEIGHT_DECAY = 1e-4
NN_SEED = 0
NN_LOG_EVERY = 50

# Frozen mix from Phase 1/3. Do not re-open.
FROZEN_MIX = "alpha"
FROZEN_MIX_ALPHA = 0.25
FROZEN_MIX_LABEL = "alpha_0.25"
ENHANCED_TREE_NESTED_VCT_BRIER = 0.15951

KEY_COLS = ("map_id", "round_num", "t")
NN_OUT_DIR = OUT_DIR / "nn"
SEQUENCE_CACHE_DIR = NN_OUT_DIR / "round_tensors"
TCN_OOF_PATH = OUT_DIR / "oof" / "tcn.parquet"
GRU_OOF_PATH = OUT_DIR / "oof" / "gru.parquet"
FUSION_OOF_PATH = OUT_DIR / "oof" / "fusion.parquet"
TREE_OOF_PATH = OUT_DIR / "oof" / "enhanced.parquet"
FUSION_METRICS_PATH = OUT_DIR / "fusion.json"
PREFIX_TREE_OOF_PATH = OUT_DIR / "oof" / "prefix_tree.parquet"
RESIDUAL_MLP_OOF_PATH = OUT_DIR / "oof" / "residual_mlp.parquet"
RESIDUAL_TCN_OOF_PATH = OUT_DIR / "oof" / "residual_tcn.parquet"
RESIDUAL_METRICS_PATH = OUT_DIR / "residual.json"
ENHANCED_TREE_SPEC = {
    "num_leaves": 31,
    "min_data_in_leaf": 100,
    "learning_rate": 0.03,
    "feature_fraction": 0.7,
}

# Frozen development vocabs. Never rebuild from locked / holdout dates.
VOCAB_AGENT_PATH = AGENT_POOL_PATH
VOCAB_WEAPON_PATH = WEAPON_POOL_PATH
HOLDOUT_PATH = HOLDOUT_MANIFEST

INNER_TAIL_FRAC = INNER_ES_TAIL_FRAC
INNER_NO_TAIL_EPOCHS = INNER_ES_NO_TAIL_ROUNDS

SLOT_CONT_CHANNELS = (
    "alive",
    "hp_norm",
    "armor_norm",
    "loadout_norm",
    "holding_spike",
    "x",
    "y",
    "speed",
    "facing_x",
    "facing_y",
    "pos_age_norm",
    "life_known", "position_valid", "position_missing", "speed_valid",
    "dist_site_min", "site_valid", "dist_spike", "spike_valid",
)
CONTEXT_CHANNELS = (
    "planted",
    "spike_ms_left_norm",
    "action_ms_norm",
    "score_atk_norm",
    "score_def_norm",
    "plant_x", "plant_y", "plant_valid",
    *(f"map_{name}" for name in MAP_NAMES), "map_unknown",
)
N_CONT_CHANNELS = len(SLOT_CONT_CHANNELS) + len(CONTEXT_CHANNELS)

HP_SCALE = 150.0
ARMOR_SCALE = 50.0
LOADOUT_SCALE = 5000.0
POS_AGE_SCALE = 5000.0
SPIKE_MS_SCALE = 45_000.0
ACTION_MS_SCALE = 100_000.0
SCORE_SCALE = 13.0

OPTIONAL_SLOT_STEMS = (
    "hp",
    "armor",
    "loadout",
    "holding_spike",
    "speed",
    "facing_x",
    "facing_y",
    "pos_age",
    "dist_site_min",
    "dist_spike",
    "smoke_charges",
    "flash_charges",
    "recon_charges",
)

ROOT = Path(__file__).resolve().parents[2]
