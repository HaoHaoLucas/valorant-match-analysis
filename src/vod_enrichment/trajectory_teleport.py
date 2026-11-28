"""Shared eligibility for visually supported teleports."""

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
