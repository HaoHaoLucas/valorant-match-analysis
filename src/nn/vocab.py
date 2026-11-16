"""Load frozen development agent/weapon pools. Unseen names map to UNK.

Do not rebuild pools from locked dates or future harvest. The LightGBM
writer owns `agent_pool.json` / `weapon_pool.json`; this module is read-only.
"""

from __future__ import annotations

from pathlib import Path

from lightgbm.map_meta import (
    PAD_ID,
    UNK_ID,
    UNK_NAME,
    agent_id_map,
    load_agent_pool,
    load_weapon_pool,
    weapon_id_map,
)

__all__ = [
    "PAD_ID",
    "UNK_ID",
    "UNK_NAME",
    "encode_name",
    "load_frozen_vocabs",
    "n_agent_codes",
    "n_weapon_codes",
    "vocab_maps",
]

from .config import VOCAB_AGENT_PATH, VOCAB_WEAPON_PATH


def load_frozen_vocabs(
    *,
    agent_path: Path | None = None,
    weapon_path: Path | None = None,
) -> tuple[list[str], list[str]]:
    """Read already-frozen pools. Raises if files are missing (do not harvest locked)."""
    agents_file = agent_path if agent_path is not None else VOCAB_AGENT_PATH
    weapons_file = weapon_path if weapon_path is not None else VOCAB_WEAPON_PATH
    if not agents_file.exists() or not weapons_file.exists():
        raise FileNotFoundError(
            "frozen development vocabs missing; expected "
            f"{agents_file} and {weapons_file}. Do not rebuild from locked dates."
        )
    return load_agent_pool(agents_file), load_weapon_pool(weapons_file)


def encode_name(name: str | None, mapping: dict[str, int]) -> int:
    """Empty → PAD (0). Known → pool id (≥2). Unseen → UNK (1)."""
    text = str(name or "").strip().lower()
    if not text or text == UNK_NAME.lower():
        if text == UNK_NAME.lower():
            return UNK_ID
        return PAD_ID
    return int(mapping.get(text, UNK_ID))


def vocab_maps(
    agents: list[str] | None = None,
    weapons: list[str] | None = None,
    *,
    agent_path: Path | None = None,
    weapon_path: Path | None = None,
) -> tuple[dict[str, int], dict[str, int]]:
    if agents is None or weapons is None:
        loaded_a, loaded_w = load_frozen_vocabs(agent_path=agent_path, weapon_path=weapon_path)
        agents = agents if agents is not None else loaded_a
        weapons = weapons if weapons is not None else loaded_w
    return agent_id_map(agents), weapon_id_map(weapons)


def n_agent_codes(pool: list[str]) -> int:
    return len(pool) + 2  # PAD + UNK + names


def n_weapon_codes(pool: list[str]) -> int:
    return len(pool) + 2
