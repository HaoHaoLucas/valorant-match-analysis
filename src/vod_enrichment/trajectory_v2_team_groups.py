"""Recover ambiguous positions along visible team-colored detections in one life."""

from collections import defaultdict
from itertools import combinations, groupby
import math

from .trajectory_route_appearance import valid
from .trajectory_visual_trials import transform
from .trajectory_v2 import MAX_SAMPLE_GAP, SPEED, minimap_players, detection_eligibility
from .trajectory_v2_team_path import bracket_team_paths
from .trajectory_v2_last_slot import confirmed_sequences, last_slot_choices, native_tracks


MEASURED = {"observed", "tracked", "group_shared"}


def _evidence(frame, observation, teams):
    players = {p["player_uid"]: p for p in frame["players"]}
    owners = defaultdict(set)
    for uid, p in players.items():
        if p["position_source"] in MEASURED:
            for did in p["observation_ids"]:
                owners[did].add(uid)
    boxes = defaultdict(list)
    eligible = detection_eligibility(observation, teams)
    for det in observation["detections"]:
        team = det.get("visual_team_uid")
        if team is None:
            continue
        claimed = owners[det["detection_id"]]
        if all(teams[u] == team for u in claimed):
            if det["detection_id"] in eligible:
                det = dict(det, pov_uids=eligible[det["detection_id"]])
            boxes[team].append((det, claimed))
    missing = defaultdict(set)
    for uid, p in players.items():
        if p["life_state"] != "dead" and p["position_source"] not in MEASURED:
            missing[teams[uid]].add(uid)
    return players, boxes, missing


def _follow(uid, team, sequence, anchor, step, diameter, result):
    """Stop at loss of the peer, a fork, or an unresolved spare team slot."""
    t, _, players, by_team, _ = sequence[anchor]
    root = players[uid]
    xy = root["position"]
    peers = {
        u
        for det, owners in by_team[team]
        if math.dist(xy, det["center_plot"]) <= 1.5 * diameter
        for u in owners
        if u != uid
    }
    support = root["observation_ids"]
    for j in range(anchor + step, len(sequence) if step > 0 else -1, step):
        now, _, players, by_team, missing = sequence[j]
        if uid not in missing[team] or abs(now - t) > MAX_SAMPLE_GAP:
            break
        candidates = []
        for det, claimed in by_team[team]:
            if "pov_uids" in det and uid not in det["pov_uids"]:
                continue
            d = math.dist(xy, det["center_plot"])
            if d > min(1.5 * diameter, diameter * 0.60 + SPEED * abs(now - t)):
                continue
            if (claimed and peers & claimed) or (
                not claimed and missing[team] == {uid}
            ):
                candidates.append((det, claimed))
        if not candidates:
            break
        centers = [d["center_plot"] for d, _ in candidates]
        claimed = set().union(*(owners for _, owners in candidates))
        # Multiple unclaimed boxes cannot determine the last slot. Multiple
        # familiar peers can support the same location while their icons touch.
        if len(centers) > 1 and (
            not claimed
            or any(math.dist(a, b) > diameter for a, b in combinations(centers, 2))
        ):
            break
        xy = tuple(sum(axis) / len(centers) for axis in zip(*centers))
        radius = diameter + max(math.dist(xy, center) for center in centers)
        ids = tuple(sorted(d["detection_id"] for d, _ in candidates))
        peers &= claimed
        t = now
        result[j].append((ids, xy, claimed, support, radius))


def _fill_gap(uid, team, sequence, left, right, diameter, frames, choices=None):
    seedless = left < 0 and right == len(sequence)
    if choices is None:
        choices = defaultdict(list)
    if left >= 0:
        _follow(uid, team, sequence, left, 1, diameter, choices)
    if right < len(sequence):
        _follow(uid, team, sequence, right, -1, diameter, choices)
    accepted = {}
    for j, evidence in sorted(choices.items()):
        if not left < j < right:
            continue
        ids, xy, peers, _, radius = evidence[0]
        if any(other[0] != ids for other in evidence):
            continue
        t, i, _, _, _ = sequence[j]
        if any(
            math.dist(xy, sequence[k][2][uid]["position"])
            > diameter + SPEED * abs(t - sequence[k][0])
            for k in (left, right)
            if 0 <= k < len(sequence)
        ):
            continue
        kind = "group_shared" if peers else "tracked"
        update = dict(
            position=list(xy),
            position_source=kind,
            identity_status="ambiguous",
            method="v2_last_team_slot" if seedless else "v2_visible_team_group",
            observation_ids=list(ids),
            support_ids=sorted({d for _, _, _, root, _ in evidence for d in root}),
            identity_candidates=sorted({uid} | peers),
            uncertainty={"radius_percent": radius},
        )
        if seedless:
            update["break_before"] = True
        # Apply after collecting all players so inferred points cannot become new anchors.
        accepted[j] = (i, update)
    output = {i: point for i, point in accepted.values()}
    endpoints = dict(accepted)
    for j in (left, right):
        if 0 <= j < len(sequence):
            _, i, players, _, _ = sequence[j]
            endpoints[j] = (i, players[uid])
    for j, (i, point) in endpoints.items():
        if j - 1 not in endpoints or (j - 1 not in accepted and j not in accepted):
            continue
        a, prev = endpoints[j - 1]
        dt = sequence[j][0] - sequence[j - 1][0]
        if dt > MAX_SAMPLE_GAP or math.dist(prev["position"], point["position"]) > 2.0 + SPEED * dt:
            continue
        if j in accepted and j - 1 in accepted and prev["identity_candidates"] != point["identity_candidates"]:
            continue
        if seedless:
            # The witness detections identify one continuous run on one native track.
            if prev["support_ids"] != point["support_ids"]:
                continue
            point["break_before"] = False
        estimate = point if j in accepted else prev
        for k in range(a + 1, i):
            alpha = (frames[k]["video_ms"] - frames[a]["video_ms"]) / dt
            output[k] = dict(
                estimate,
                position=[
                    x + (y - x) * alpha
                    for x, y in zip(prev["position"], point["position"])
                ],
                position_source="interpolated",
                observation_ids=[],
                support_ids=prev["observation_ids"] + point["observation_ids"],
                uncertainty={
                    "radius_percent": max(
                        (prev.get("uncertainty") or {}).get("radius_percent", 0),
                        (point.get("uncertainty") or {}).get("radius_percent", 0),
                    )
                    + SPEED * dt / 2
                },
            )
    return output


def _joined_runs(proposals, frames, slot):
    """Require both joins and every interior step to fit the motion envelope."""
    for _, indices in groupby(enumerate(sorted(proposals)), key=lambda item: item[1] - item[0]):
        run = [i for _, i in indices]
        start, end = run[0], run[-1]
        for i in range(max(1, start), min(end + 2, len(frames))):
            before, after = frames[i - 1], frames[i]
            dt = after["video_ms"] - before["video_ms"]
            if dt > MAX_SAMPLE_GAP or not valid(before) or not valid(after):
                continue
            a = proposals.get(i - 1, before["players"][slot])["position"]
            b = proposals.get(i, after["players"][slot])["position"]
            if a is not None and b is not None and math.dist(a, b) > 2.0 + SPEED * dt:
                break
        else:
            for i in run:
                yield i, proposals[i]


def _team_ticks(raw, routes, source):
    frames = routes["frames"]
    teams = {p["player_uid"]: p["team_uid"] for p in raw["roster"]}
    lookup = {f["video_ms"]: i for i, f in enumerate(frames)}
    reg = source["registration"]
    w, h = reg["rect"][2:]
    x, y = w / 2, h / 2
    origin = transform((x, y), reg)
    dia = source["avatar_diameter_px"]
    diameter = max(
        math.dist(origin, transform(p, reg)) for p in ((x + dia, y), (x, y + dia))
    )
    ticks = {}
    for ob in raw["observations"]:
        i = lookup[ob["video_ms"]]
        if ob["view_valid"] and not ob.get("cut"):
            ticks[i] = (ob["video_ms"], i, *_evidence(frames[i], ob, teams))

    # A later plugin can introduce a named observation between the detector ticks.
    # It still divides the gap even if it has no team-colored detection of its own.
    for i, frame in enumerate(frames):
        if i not in ticks and any(p["position_source"] in MEASURED for p in frame["players"]):
            ticks[i] = (frame["video_ms"], i, *_evidence(frame, {"detections": []}, teams))

    return teams, ticks, diameter


def apply_team_groups(raw, routes, source):
    """Use the frozen assignment. No video decoding or new named identity anchors."""
    frames = routes["frames"]
    teams, ticks, diameter = _team_ticks(raw, routes, source)

    changes = {}
    scope = minimap_players(raw)
    native = None
    decoys = {p["player_uid"] for p in raw["roster"] if (p.get("agent") or "").casefold() == "yoru"}
    transits = defaultdict(list)
    for kind in ("visual_relocations", "possible_visual_relocations"):
        for event in raw.get(kind, ()):
            if event.get("previous_video_ms") is not None:
                transits[event["player_uid"]].append((event["previous_video_ms"], event["video_ms"]))
    for uid, team in teams.items():
        if scope is not None and uid not in scope:
            continue
        segment = []
        previous_time = known_life = None

        def finish():
            nonlocal native
            roots = [
                j
                for j, tick in enumerate(segment)
                if tick[2][uid]["position_source"] in MEASURED
            ]
            if roots:
                for a, b in zip([-1, *roots], [*roots, len(segment)]):
                    if b - a < 2 or any(
                        segment[j][2][uid].get("native_neighbor_ids") for j in (a, b) if 0 <= j < len(segment)
                    ):
                        continue
                    if (
                        a >= 0
                        and b < len(segment)
                        and segment[b][0] - segment[a][0] <= MAX_SAMPLE_GAP
                    ):
                        continue
                    proposed = _fill_gap(
                        uid, team, segment, a, b, diameter, frames
                    )
                    for i, state in _joined_runs(proposed, frames, slot):
                        changes[i, uid] = state
            elif len(segment) >= 2:
                if native is None:
                    native = native_tracks(raw, source["avatar_diameter_px"])
                teammates = [u for u in teams if teams[u] == team]
                for sequence in confirmed_sequences(segment, frames, slot, transits[uid]):
                    choices = last_slot_choices(uid, team, sequence, diameter, native, teammates, decoys)
                    proposed = _fill_gap(uid, team, sequence, -1, len(sequence), diameter, frames, choices)
                    for i, state in _joined_runs(proposed, frames, slot):
                        changes[i, uid] = state
            segment.clear()

        slot = next(
            i for i, p in enumerate(frames[0]["players"]) if p["player_uid"] == uid
        )
        for i, f in enumerate(frames):
            p = f["players"][slot]
            life = p.get("life_segment_id")
            visible = (
                valid(f)
                and not f.get("validity", {}).get("broadcast_replay")
                and p["life_state"] != "dead"
                and not p.get("identity_conflict")
            )
            if (
                not visible
                or p.get("verified_displacement")
                or p.get("boundary_reason") == "native_teleport_timing_unconfirmed"
                or (
                    previous_time is not None
                    and f["video_ms"] - previous_time > MAX_SAMPLE_GAP
                )
                or (known_life is not None and life is not None and known_life != life)
            ):
                finish()
                known_life = None
            if visible and i in ticks:
                segment.append(ticks[i])
            if visible and life is not None:
                known_life = life
            previous_time = f["video_ms"]
        finish()
        bracket_team_paths(frames, ticks, uid, team, slot, diameter, changes)
    return _apply_changes(frames, changes)


def _apply_changes(frames, changes, *, repaired_paths=False):
    for i, f in enumerate(frames):
        for slot, p in enumerate(f["players"]):
            uid = p["player_uid"]
            change = changes.get((i, uid))
            if change:
                p.pop("identity_support_ids", None)
                p.update(change)
                if p["life_state"] == "unknown":
                    p["conditional_alive"] = True
            if i and (change or (i - 1, uid) in changes):
                prev = frames[i - 1]["players"][slot]["position"]
                if prev is not None and p["position"] is not None:
                    dt = f["video_ms"] - frames[i - 1]["video_ms"]
                    if math.dist(prev, p["position"]) > 1 + SPEED * dt:
                        p["break_before"] = True
                    elif (repaired_paths and dt <= MAX_SAMPLE_GAP
                          and valid(f) and valid(frames[i - 1])
                          and p.get("boundary_reason") == "unsupported_prior_reacquisition"
                          and not p.get("verified_displacement")):
                        # The replacement now joins the original observation on camera.
                        p.pop("boundary_reason", None)
                        p["break_before"] = False
    return len(changes)

def isolated_brackets(frames, slot, teams):
    """Find weak roots that can be independently checked against team-colored paths."""
    roots = [i for i, f in enumerate(frames) if f["players"][slot]["position_source"] in MEASURED]

    def contested(i):
        p = frames[i]["players"][slot]
        return (p.get("method") == "v2_track_assignment" and p["identity_status"] == "ambiguous"
                and len({teams[u] for u in p.get("identity_candidates", ()) if u in teams}) > 1)

    def individual(i):
        p = frames[i]["players"][slot]
        return (p["position_source"] in ("observed", "tracked")
                and (p["identity_status"] == "assigned" or p.get("identity_candidates") == [p["player_uid"]]))

    for mixed, items in groupby(enumerate(roots), key=lambda item: contested(item[1])):
        if not mixed:
            continue
        run = list(items)
        start, end = run[0][0], run[-1][0]
        if start == 0 or end + 1 == len(roots):
            continue
        a, b = roots[start - 1], roots[end + 1]
        if individual(a) and individual(b) and all(
            frames[k]["players"][slot].get("method") in ("v2_track_assignment", "v2_bracket", "v2_last_or_next_location")
            for k in range(a + 1, b)
        ):
            yield a, tuple(i for _, i in run), b

    for a, mid, b in zip(roots, roots[1:], roots[2:]):
        times = [frames[i]["video_ms"] for i in (a, mid, b)]
        if min(times[1]-times[0], times[2]-times[1]) <= MAX_SAMPLE_GAP:
            continue
        left, point, right = (frames[i]["players"][slot] for i in (a, mid, b))
        if (point.get("method") != "v2_track_assignment" or point["position_source"] != "tracked"
                or point.get("identity_support_ids") != point.get("observation_ids")
                or len(point.get("observation_ids", ())) != 1):
            continue
        if not all(p["position_source"] == "observed" and p["identity_status"] == "assigned"
                   for p in (left, right)):
            continue
        if all(i == mid or frames[i]["players"][slot].get("method") == "v2_bracket"
               for i in range(a+1, b)):
            yield a, (mid,), b


def repair_isolated_brackets(raw, routes, source):
    frames = routes["frames"]
    if not frames:
        return 0
    roster_teams = {p["player_uid"]: p["team_uid"] for p in raw["roster"]}
    cases = [(slot, p["player_uid"], list(isolated_brackets(frames, slot, roster_teams)))
             for slot, p in enumerate(frames[0]["players"])]
    if not any(brackets for _, _, brackets in cases):
        return 0
    teams, ticks, diameter = _team_ticks(raw, routes, source)
    changes = {}
    for slot, uid, brackets in cases:
        bracket_team_paths(frames, ticks, uid, teams[uid], slot, diameter, changes, brackets)
    return _apply_changes(frames, changes, repaired_paths=True)
