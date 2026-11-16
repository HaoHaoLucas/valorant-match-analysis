from __future__ import annotations

import json
from collections import Counter
from typing import Any

from .constants import CHINA_EVENT, OUT_DIR


def split_name(event_name: str | None) -> str:
    if event_name == CHINA_EVENT:
        return "china"
    return "train"


def write_audit(report: dict[str, Any]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "audit.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    lines = [
        "# Winprob preprocessing audit",
        "",
        f"- Catalog unique maps: {report['catalog_unique_maps']}",
        f"- Catalog duplicate map_ids: {report['catalog_duplicate_map_ids']}",
        f"- Usable rounds: {report['usable_rounds']} (train {report['train_usable']}, china {report['china_usable']}, vct {report.get('vct_usable', 0)}, vcl {report.get('vcl_usable', 0)})",
        f"- Dropped illegal rounds: {report['dropped_rounds']}",
        f"- winType timeExpired kept: {report['win_type_counts'].get('timeExpired', 0)}",
        f"- Rounds with playerStates ID count != 10: {report['playerstates_not_10']}",
        f"- Maps whose roster has 11 IDs: {report['roster_11_maps']}",
        f"- All maps have 10 agents: {report['all_maps_ten_agents']}",
        f"- freezetimeEndT > 40s (original, before clock normalize): {report['long_freeze_rounds']}",
        f"- freeze max_ms original: {report['freeze_max_ms']} ({report['freeze_max_map_round']})",
        f"- Pre-round idle/pause ms removed: {report.get('pause_ms_removed', 0)}",
        f"- Rounds snapped freeze down to 45s: {report.get('rounds_snapped_to_45s', 0)}",
        f"- freeze > 45s after normalize: {report.get('freeze_gt_45s_after', 0)}",
        "",
        "## Dropped rounds",
        "",
    ]
    for row in report["dropped"]:
        lines.append(
            f"- `{row['map_id']}` round {row['round_num']}: {', '.join(row['reasons'])}"
        )
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- Active players are `agents.keys()` (10). Extra roster/playerStates IDs are treated as subs and ignored.",
            "- `timeExpired` is a valid label, not an illegal round.",
            "- Pre-round motionless pause is collapsed; remaining freeze longer than 45s is snapped down to 45s. Normal ~28.5s buy phases are not padded up.",
            "- Mid-round pauses after freeze are not removed.",
            "- Ability remaining charges come from `playerStates.abilities` at time t. Cooldowns use a versioned static table, never this match's future casts.",
            "- Bomb-site and spawn coordinates are frozen map metadata, not plants from the current replay.",
            "",
        ]
    )
    (OUT_DIR / "audit.md").write_text("\n".join(lines), encoding="utf-8")


def empty_counters() -> dict[str, Any]:
    return {
        "catalog_unique_maps": 0,
        "catalog_duplicate_map_ids": ["231-m2"],
        "maps_read": 0,
        "usable_rounds": 0,
        "train_usable": 0,
        "china_usable": 0,
        "dropped_rounds": 0,
        "train_attacker_wins": 0,
        "china_attacker_wins": 0,
        "vct_usable": 0,
        "vcl_usable": 0,
        "win_type_counts": Counter(),
        "playerstates_not_10": 0,
        "playerstates_11": 0,
        "roster_11_maps": 0,
        "all_maps_ten_agents": True,
        "long_freeze_rounds": 0,
        "freeze_gt_90s": 0,
        "freeze_max_ms": 0,
        "freeze_max_map_round": "",
        "pause_ms_removed": 0.0,
        "rounds_snapped_to_45s": 0,
        "freeze_gt_45s_after": 0,
        "dropped": [],
        "eleven_playerstate_rounds": [],
        "agent_counts": Counter(),
        "roster_counts": Counter(),
    }
