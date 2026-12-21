from __future__ import annotations

from typing import Any

try:
    from .constants import HELD_IGNORE, PISTOL_HELD, PRIMARY_HELD
except ImportError:
    from constants import HELD_IGNORE, PISTOL_HELD, PRIMARY_HELD

SCALAR_FIELDS = (
    "alive",
    "armor",
    "money",
    "health",
    "weapon",
    "maxHealth",
    "loadoutValue",
)


def _clip_hp(health: Any, max_health: Any) -> float:
    try:
        hp = float(health)
    except (TypeError, ValueError):
        hp = 0.0
    try:
        cap = float(max_health)
    except (TypeError, ValueError):
        cap = 100.0
    if cap <= 0:
        cap = 100.0
    return max(0.0, min(hp, cap))


def _merge_state(prev: dict[str, Any], raw: dict[str, Any]) -> dict[str, Any]:
    out = dict(prev)
    for field in SCALAR_FIELDS:
        if field in raw:
            out[field] = raw[field]
    if "abilities" in raw:
        incoming = raw.get("abilities")
        if incoming:
            by_id: dict[str, Any] = {}
            for item in out.get("abilities") or []:
                if isinstance(item, dict) and item.get("id"):
                    by_id[str(item["id"])] = item
            for item in incoming:
                if isinstance(item, dict) and item.get("id"):
                    by_id[str(item["id"])] = item
            out["abilities"] = list(by_id.values())
    if "t" in raw:
        out["t"] = raw["t"]
        out["state_t"] = raw["t"]
    # Keep whether this particular state update explicitly asserted life.  A
    # later state which merely omits ``alive`` must not resurrect a kill.
    out["alive_explicit"] = bool(raw.get("_alive_explicit", "alive" in raw))
    return out


def _default_state() -> dict[str, Any]:
    return {
        "t": 0,
        "state_t": None,
        "alive": True,
        "alive_explicit": False,
        "armor": 0,
        "money": 0,
        "health": 100,
        "weapon": None,
        "maxHealth": 100,
        "loadoutValue": 0,
        "abilities": None,
        "abilities_known": False,
        "pos": None,
        "pos_t": None,
        "view": None,
    }


def collapse_player_states(states: list[Any]) -> list[dict[str, Any]]:
    """Field-merge same-timestamp records, then forward-fill their state."""
    if not states:
        return []
    ordered: list[dict[str, Any]] = []
    for item in states:
        if not isinstance(item, dict) or "t" not in item:
            continue
        ordered.append(item)
    ordered.sort(key=lambda s: (float(s["t"]),))
    collapsed: list[dict[str, Any]] = []
    for item in ordered:
        t = float(item["t"])
        if collapsed and abs(float(collapsed[-1]["t"]) - t) < 1e-6:
            # Replay updates at one timestamp can carry disjoint fields.  Keep
            # their source order and merge them before the normal forward fill.
            merged = dict(collapsed[-1])
            for field, value in item.items():
                if field != "abilities":
                    merged[field] = value
            if "abilities" in item:
                by_id = {
                    str(row["id"]): row
                    for row in (merged.get("abilities") or [])
                    if isinstance(row, dict) and row.get("id")
                }
                for row in item.get("abilities") or []:
                    if isinstance(row, dict) and row.get("id"):
                        by_id[str(row["id"])] = row
                merged["abilities"] = list(by_id.values())
            merged["_alive_explicit"] = bool(
                merged.get("_alive_explicit", False) or "alive" in item
            )
            collapsed[-1] = merged
        else:
            first = dict(item)
            first["_alive_explicit"] = "alive" in item
            collapsed.append(first)
    filled: list[dict[str, Any]] = []
    prev = _default_state()
    for item in collapsed:
        prev = _merge_state(prev, item)
        row = dict(prev)
        row["abilities_known"] = prev.get("abilities") is not None
        row["hp"] = _clip_hp(row.get("health"), row.get("maxHealth"))
        row["alive"] = bool(row.get("alive"))
        filled.append(row)
    return attach_slot_weapons(filled)


def explicitly_revived_after(
    filled: list[dict[str, Any]], kill_t: float, t: float
) -> bool:
    """Whether a state explicitly marks a player alive after a recorded kill."""
    return any(
        float(row.get("t", float("inf"))) > kill_t + 1e-6
        and float(row.get("t", float("inf"))) <= t + 1e-6
        and bool(row.get("alive_explicit"))
        and bool(row.get("alive"))
        for row in filled
    )


def attach_positions(
    filled: list[dict[str, Any]],
    snapshots: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    snaps = sorted(snapshots, key=lambda s: float(s["t"]))
    si = 0
    last_pos = None
    last_t = None
    last_view = None
    out: list[dict[str, Any]] = []
    for row in filled:
        t = float(row["t"])
        while si < len(snaps) and float(snaps[si]["t"]) <= t:
            last_pos = snaps[si].get("pos")
            last_view = snaps[si].get("viewVector")
            last_t = float(snaps[si]["t"])
            si += 1
        row = dict(row)
        row["pos"] = last_pos
        row["pos_t"] = last_t
        row["view"] = last_view
        out.append(row)
    return out


def state_at_or_before(filled: list[dict[str, Any]], t: float) -> dict[str, Any]:
    # Until the first observation there is no usable state. In particular a
    # delayed spawn/death record must not describe an earlier query.
    chosen = None
    for row in filled:
        if float(row["t"]) <= t + 1e-6:
            chosen = row
        else:
            break
    out = dict(chosen) if chosen is not None else {
        **_default_state(), "alive": None, "health": None, "hp": None,
        "money": None, "armor": None, "loadoutValue": None,
    }
    out["state_known"] = chosen is not None
    if out.get("pos") is not None and not out.get("alive"):
        out["pos_usable"] = False
    else:
        out["pos_usable"] = out.get("pos") is not None
    return out


def _weapon_name(weapon: Any) -> str:
    if weapon is None:
        return ""
    return str(weapon).strip().lower()


def infer_slot_weapon(held: str, *, last_primary: str, last_pistol: str) -> tuple[str, str, str]:
    """Update running primary/pistol from a held gun. Slot = primary else pistol."""
    name = _weapon_name(held)
    if not name or name in HELD_IGNORE:
        return last_primary, last_pistol, last_primary or last_pistol
    if name in PRIMARY_HELD:
        last_primary = name
    elif name in PISTOL_HELD:
        last_pistol = name
    else:
        last_primary = name
    return last_primary, last_pistol, last_primary or last_pistol


def attach_slot_weapons(filled: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Replace in-hand gun with last primary this round, else last pistol."""
    last_primary = ""
    last_pistol = ""
    out: list[dict[str, Any]] = []
    for row in filled:
        last_primary, last_pistol, slot = infer_slot_weapon(
            row.get("weapon"),
            last_primary=last_primary,
            last_pistol=last_pistol,
        )
        item = dict(row)
        item["held_weapon"] = _weapon_name(row.get("weapon"))
        item["slot_weapon"] = slot
        out.append(item)
    return out
