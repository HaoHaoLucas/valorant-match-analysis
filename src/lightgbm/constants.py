from __future__ import annotations

import os
from pathlib import Path

ROOT = (
    Path(os.environ["VLR_DATA_ROOT"]).resolve()
    if os.environ.get("VLR_DATA_ROOT")
    else Path(__file__).resolve().parents[2]
)
VCT_DIR = ROOT / "exports" / "vct_2026"
OUT_DIR = ROOT / "exports" / "winprob" / "lightgbm"

CHINA_EVENT = "VCT 2026: China Stage 2"

VALID_SIDES = frozenset({"A", "B"})
VALID_WIN_TYPES = frozenset(
    {
        "opponentEliminated",
        "bombExploded",
        "bombDefused",
        "timeExpired",
    }
)

TERMINAL_EVENT_TYPES = frozenset({"defuse", "explode"})
EVENT_SAMPLE_TYPES = frozenset({"kill", "plant", "defuse", "explode"})

GRID_MS = 1000
SPIKE_MS_HINT = 45_000
ATTACK_CLOCK_HINT_MS = 100_000
LONG_FREEZE_MS = 40_000
TARGET_FREEZE_MS = 45_000

SMOKE_AGENTS = frozenset({"brimstone", "omen", "astra", "clove", "viper", "harbor"})
FLASH_AGENTS = frozenset(
    {"phoenix", "yoru", "skye", "kayo", "breach", "gekko", "reyna", "neon", "waylay"}
)
RECON_AGENTS = frozenset({"sova", "fade", "skye", "cypher", "kayo", "tejo", "deadlock"})

ALIVE_SLOTS = 5

RIFLE_HELD = frozenset({"vandal", "phantom", "bulldog", "guardian"})
SNIPER_HELD = frozenset({"operator", "marshal", "outlaw"})
SMG_SHOTGUN_HELD = frozenset({"spectre", "stinger", "bucky", "judge", "ares", "odin"})
PISTOL_HELD = frozenset({"bandit", "classic", "shorty", "frenzy", "ghost", "sheriff"})
# Slot guns: last primary this round, else last pistol. Spike / knife are ignored.
PRIMARY_HELD = RIFLE_HELD | SNIPER_HELD | SMG_SHOTGUN_HELD
HELD_IGNORE = frozenset({"spike"})

# 1-based ids at train time; 0 = empty slot / no gun in hand.
WEAPON_POOL = tuple(
    sorted(
        RIFLE_HELD
        | SNIPER_HELD
        | SMG_SHOTGUN_HELD
        | PISTOL_HELD
        | {"spike"}
    )
)
