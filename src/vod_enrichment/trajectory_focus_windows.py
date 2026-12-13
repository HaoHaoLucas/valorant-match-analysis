"""Select native observer ticks from route contradictions before opening video."""

from collections import defaultdict
from itertools import combinations
from math import dist

from .agent_names import agent_key
from .alignment import valid_minimap_frame
from .trajectory_team_paths import valid_point


def _clusters(times, max_gap):
    group = []
    for t in times:
        if group and t - group[-1] > max_gap:
            yield group
            group = []
        group.append(t)
    if group:
        yield group


def _double_portrait(tick, members, diameter):
    strong = [
        d
        for d in tick["detections"]
        if d.get("detector_score", 0) >= 0.55
        and valid_point(d.get("center_plot"))
        and sum(d.get("visual_identity_scores", {}).get(u, 0) for u in members) >= 0.8
    ]
    return any(
        dist(a["center_plot"], b["center_plot"]) > 1.5 * diameter
        for a, b in combinations(strong, 2)
    )


def focus_windows(scene):
    """Spot collisions, crossed final portraits and sustained same-agent duplicates.

    Route positions nominate review intervals only. Neither team nor location is
    assigned from the path being challenged.
    """
    groups = defaultdict(list)
    for u, p in scene.roster.items():
        groups[agent_key(p["agent"].casefold())].append(u)
    diameter = (
        100 * scene.raw["avatar_diameter_px"] / scene.src["registration"]["rect"][2]
    )
    windows = []
    for agent, members in groups.items():
        close = []
        shared = set()
        jumps = []
        crossed = []
        copies = []
        previous = {}
        opponents = len(members) == 2 and len({scene.teams[u] for u in members}) == 2
        if not (opponents or agent == "yoru" and len(members) == 1):
            continue
        if opponents:
            for t in scene.times:
                if not valid_minimap_frame(scene.tm[t]):
                    previous.clear()
                    continue
                for u in members:
                    p = scene.player(t, u)
                    ids = p.get("observation_ids", ())
                    if not ids or not valid_point(p.get("position")):
                        continue
                    if any(
                        oid.startswith("last-portrait:" + v + ":")
                        for oid in ids
                        for v in members
                        if v != u
                    ):
                        crossed.append(t)
                    if u in previous:
                        tt, xy = previous[u]
                        if 0 < t - tt < 5000 and dist(p["position"], xy) > 8 + 0.009 * (
                            t - tt
                        ):
                            jumps.append(t)
                    previous[u] = (t, p["position"])
        for t in scene.ot:
            tick = scene.obs[t]
            if (
                not valid_minimap_frame(tick)
                or tick.get("cut")
                or not valid_minimap_frame(scene.tm[t])
            ):
                continue
            if opponents:
                p, q = (scene.player(t, u) for u in members)
                if (
                    all(
                        valid_point(x.get("position")) and x.get("life_state") != "dead"
                        for x in (p, q)
                    )
                    and dist(p["position"], q["position"]) <= 1.5
                ):
                    close.append(t)
                    if set(p.get("observation_ids", ())) & set(
                        q.get("observation_ids", ())
                    ):
                        shared.add(t)
            elif _double_portrait(tick, members, diameter):
                copies.append(t)

        def add(why, start, stop):
            windows.append(
                dict(reason=why, player_uids=list(members), start_ms=start, end_ms=stop)
            )

        for hits in _clusters(crossed, 500):
            add("crossed_last_portrait", hits[0] - 8000, hits[-1] + 800)
        for hits in _clusters(close, 750):
            if len(hits) >= 3 and (
                shared.intersection(hits)
                or any(hits[0] - 4000 <= t <= hits[-1] + 4000 for t in jumps)
            ):
                add("opposing_mirror_collision", hits[0] - 2750, hits[-1] + 2750)
        for hits in _clusters(copies, 500):
            if len(hits) >= 10 and hits[-1] - hits[0] >= 1200:
                add("simultaneous_portraits", hits[0] - 1000, hits[-1] + 1000)
    return windows


def available(scene, t):
    """Protect all parties to an attribution, including an existing owner."""
    raw = scene.raw["frames"][scene.index[t]]
    live = scene.tm[t]
    if any(not valid_minimap_frame(f) or f.get("cut") for f in (live, raw)) or any(
        p.get("provenance", {}).get("human_confirmed")
        for f in (live, raw)
        for p in f.get("players", ())
    ):
        return False
    members = raw.get("players", ())
    if len(members) != len(scene.teams) or {
        p.get("player_uid") for p in members
    } != set(scene.teams):
        return False
    obs = scene.obs.get(t)
    if obs is None:
        return True
    return bool(
        valid_minimap_frame(obs)
        and not obs.get("cut")
        and not obs.get("pov_nameplate")
        and obs.get("roi_px") == scene.src["registration"]["rect"]
        and all(
            isinstance(d.get("identity_scores"), dict)
            and isinstance(d.get("visual_identity_scores"), dict)
            and not any(
                k in d
                for k in (
                    "named_pov_evidence",
                    "pov_uids",
                    "native_portrait_evidence",
                    "casualty_evidence",
                    "native_arc_evidence",
                    "shared_uids",
                )
            )
            for d in obs["detections"]
        )
    )


def requests(scene, windows):
    """Exclude existing bindings, non-live HUD and non-native detections."""
    planned = {}
    for t in scene.ot:
        if not available(scene, t):
            continue
        groups = [
            w["player_uids"] for w in windows if w["start_ms"] <= t <= w["end_ms"]
        ]
        if groups:
            planned[t] = {u: group for group in groups for u in group}
    return planned
