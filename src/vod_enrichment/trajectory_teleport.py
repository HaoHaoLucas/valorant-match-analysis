"""Shared eligibility for visually supported teleports."""

from bisect import bisect_left
from collections import defaultdict
import math

from .trajectory_route_displacements import BIND_OVERVIEW, BIND_PORTALS


TELEPORT_AGENTS = frozenset({"omen", "chamber", "yoru", "waylay", "phoenix"})


def teleport_agent(agent):
    name = agent.strip().casefold() if isinstance(agent, str) else None
    return name if name in TELEPORT_AGENTS else None


def bind_portal(source, start, end):
    if source.get("registration", {}).get("overview_sha256") != BIND_OVERVIEW:
        return None
    return next(
        (
            gate
            for gate in BIND_PORTALS
            if math.dist(start, gate[1]) <= 4 and math.dist(end, gate[2]) <= 6
        ),
        None,
    )


def continuous_speed_limit(walking_speed, agent, portal):
    """Use a wider motion allowance for fast movement and gate candidates."""
    return 2.5 * walking_speed if portal or agent == "waylay" else walking_speed


def competing_portal_switches(candidates, existing, native_times):
    """Reject a new switch when another player's interval touches the same gate."""
    times = [round(t, 3) for t in native_times]
    groups = defaultdict(list)
    for index, event in enumerate((*candidates, *existing)):
        if event.get("portal"):
            end = event["video_ms"]
            start = event.get("previous_video_ms", end)
            groups[event["portal"]].append((
                event,
                index < len(candidates),
                bisect_left(times, round(start, 3)),
                bisect_left(times, round(end, 3)),
            ))

    rejected = set()
    for peers in groups.values():
        for event, is_candidate, start, end in peers:
            if not is_candidate:
                continue
            round_uid = event.get("round_uid")
            for other, other_is_candidate, other_start, other_end in peers:
                other_round = other.get("round_uid")
                if (
                    (not other_is_candidate or other["player_uid"] != event["player_uid"])
                    and (not round_uid or not other_round or other_round == round_uid)
                    and start <= other_end + 1
                    and other_start <= end + 1
                ):
                    rejected.add(event["evidence_id"])
                    break
    return rejected



def select_portal_switches(direct, gap, existing, native_times):
    """Resolve competing owners before preferring a direct reading for one owner."""
    conflicts = competing_portal_switches(direct + gap, existing, native_times)
    direct = [e for e in direct if e["evidence_id"] not in conflicts]
    gap = [e for e in gap if e["evidence_id"] not in conflicts]
    duplicates = competing_portal_switches(gap, direct, native_times)
    return direct, {e["evidence_id"] for e in gap if e["evidence_id"] not in duplicates}
