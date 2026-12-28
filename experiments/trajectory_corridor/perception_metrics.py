"""Post-freeze diagnostics on original player snapshots and untouched detections.

Coordinates are 0–100 map units. A nearby center or a switch in the geometric
assignment is a proxy, never a visibility, identity or training label.
"""

from collections import Counter, defaultdict
from itertools import groupby
from math import dist, inf, isfinite


def xy(point):
    if not (isinstance(point, (tuple, list)) and len(point) == 2 and
            all(type(x) in (int, float) and isfinite(x) for x in point)):
        raise ValueError("Expected two finite coordinates")
    return point


def outcome(position, uid, references):
    """Missing positions are failures, never an infinite localization error."""
    if uid not in references:
        raise ValueError("Missing reference player")
    own = xy(references[uid])
    if position is None:
        return dict(error=None, nearest_other=None, hit05=False, hit1=False,
                    hit3=False, own3=False, missing=True, big10=False, follow=None)
    d = dist(xy(position), own)
    peers = sorted((dist(position, xy(point)), other)
                   for other, point in references.items() if other != uid)
    nearest, peer = peers[0] if peers else (inf, None)
    if len(peers) > 1 and peers[1][0] == nearest:
        peer = None
    return dict(error=d, nearest_other=nearest if peers else None, hit05=d <= .5,
                hit1=d <= 1, hit3=d <= 3, own3=d <= 3 and d < nearest,
                missing=False, big10=d > 10, follow=peer if d > 3 >= nearest else None)


def mutual_owners(positions, references, radius=3.0):
    """Conservative, one-to-one geometric association. Ties abstain on either side."""
    if not isfinite(radius) or radius <= 0:
        raise ValueError("Expected positive radius")
    edges = defaultdict(list)
    inverse = defaultdict(list)
    for uid, position in positions.items():
        if position is None:
            continue
        for ref, target in references.items():
            d = dist(xy(position), xy(target))
            if d <= radius:
                edges[uid].append((d, ref))
                inverse[ref].append((d, uid))

    def nearest(items):
        items = sorted(items)
        if len(items) == 1 or items[0][0] < items[1][0]:
            return items[0][1]
        return None

    result = {}
    for uid, pairs in edges.items():
        ref = nearest(pairs)
        if ref is not None and nearest(inverse[ref]) == uid:
            result[ref] = uid
    return result


def sample_state(observation, valid):
    if not valid or (observation is not None and not observation["view_valid"]):
        return "invalid"
    if observation is None:
        return "unsampled"
    # Native observation streams contain every frame. Legacy initial exports
    # store only samples, so a present legacy row is a sampling decision.
    sampled = observation.get("sampled", True)
    if type(sampled) is not bool or (not sampled and observation["detections"]):
        raise ValueError("Inconsistent sampling decision")
    if not sampled:
        return "unsampled"
    if any(d["detection_id"].startswith("last-portrait:") for d in observation["detections"]):
        raise ValueError("Expected initial observations before casualty recovery")
    return "measured" if observation["detections"] else "empty"


def evidence(uid, references, teams, observation, *, valid=True, radius=3.0):
    """Read an initial sample or a native row from trajectory_observations.frames.

    These scores may be restricted to the living roster. They are neither raw
    class probabilities nor evidence that a particular portrait was readable.
    """
    state = sample_state(observation, valid)
    if not isfinite(radius) or radius <= 0:
        raise ValueError("Expected positive radius")
    ref = xy(references[uid])
    data = dict(sample_state=state, any_ids=[], team_ids=[], closest_ids=[],
                top_ids=[], target_rank=None, target_score=None)
    if state != "measured":
        return data
    for det in observation["detections"]:
        point = xy(det["center_plot"])
        distance = dist(ref, point)
        if distance > radius:
            continue
        did = det["detection_id"]
        data["any_ids"].append(did)
        if det.get("visual_team_uid") != teams[uid]:
            continue
        data["team_ids"].append(did)
        if all(distance < dist(point, q) for key, q in references.items() if key != uid):
            data["closest_ids"].append(did)
        scores = det.get("identity_candidates", det.get("visual_identity_scores", {}))
        if "visual_identity_scores" in det and det["visual_identity_scores"] != scores:
            raise ValueError("Conflicting identity candidates")
        if not isinstance(scores, dict):
            raise ValueError("Expected roster-conditioned scores")
        if uid not in scores:
            continue
        if any(type(v) not in (int, float) or not isfinite(v) or v < 0 for v in scores.values()):
            raise ValueError("Invalid identity evidence")
        score = scores[uid]
        # A tie at the top is not a positive, unambiguous vote.
        rank = 1 + sum(v >= score for key, v in scores.items() if key != uid)
        if data["target_rank"] is None or rank < data["target_rank"]:
            data["target_rank"] = rank
        data["target_score"] = max(data["target_score"] or 0, score)
        if rank == 1 and score > 0:
            data["top_ids"].append(did)
    return data


def distinct_support(items, field):
    """Maximum number of references supported by different detection IDs.

    Supply one evidence result per reference at a single instant. This is a
    capacity diagnostic. It does not resolve ties or assign training targets.
    """
    if field not in ("any_ids", "team_ids", "closest_ids", "top_ids"):
        raise ValueError("Unknown support criterion")
    owners = {}

    def reserve(uid, visited):
        for did in items[uid][field]:
            if did in visited:
                continue
            visited.add(did)
            if did not in owners or reserve(owners[did], visited):
                owners[did] = uid
                return True
        return False

    return sum(reserve(uid, set()) for uid in items)


def first_gap(item):
    """A disjoint witness partition, not a claim of causal responsibility."""
    if item["sample_state"] != "measured":
        return item["sample_state"]
    if not item["any_ids"]:
        return "no_near_center"
    if not item["team_ids"]:
        return "no_near_team_vote"
    if not item["closest_ids"]:
        return "shared_or_closer_to_peer"
    if not set(item["closest_ids"]).intersection(item["top_ids"]):
        return "no_unique_top_vote"
    return "local_vote_available"


def _linked(a, b):
    return (a["epoch"] is not None and a["epoch"] == b["epoch"] and
            a["peers"] == b["peers"] and b["seq"] == a["seq"] + 1 and
            a["life"] != "dead" and b["life"] != "dead" and
            0 < b["t"] - a["t"] <= 1500 and 0 < b["pts"] - a["pts"] <= 1700)


def association_runs(records):
    """Sparse reference switches and persistent geometric errors.

    Require consecutive original snapshots in one valid epoch. Time is elapsed
    PTS from first to last witness, never an imputed duration per snapshot.
    """
    stats = Counter()
    runs = []
    records = sorted(records, key=lambda r: (r["rid"], r["uid"], r["t"]))
    for (rid, uid), rows in groupby(records, key=lambda r: (r["rid"], r["uid"])):
        previous = None
        streak = []
        for row in rows:
            if previous is not None and previous["t"] == row["t"]:
                raise ValueError("Duplicate player snapshot")
            linked = previous is not None and _linked(previous, row)
            if row["owner"] is not None:
                stats["mapped"] += 1
            if linked and previous["owner"] is not None and row["owner"] is not None:
                stats["comparable_edges"] += 1
                stats["switches"] += int(previous["owner"] != row["owner"])
            peer = row["follow"]
            if not linked or previous["follow"] != peer:
                streak = []
            if peer is not None:
                streak.append(row)
                if len(streak) == 3:
                    runs.append(dict(rid=rid, uid=uid, peer=peer, first=streak[0]["pts"]))
                if len(streak) >= 3:
                    runs[-1].update(last=row["pts"], points=len(streak),
                                    duration_ms=row["pts"] - streak[0]["pts"])
            previous = row
    stats["persistent_runs"] = len(runs)
    stats["persistent_ms"] = sum(r["duration_ms"] for r in runs)
    return dict(stats=dict(stats), runs=runs)


def living_time(frames, *, max_gap_ms=120):
    """Left-held native video interval lengths on a contiguous valid life.

    Only adjacent valid frames with consistent life and epoch count. The last
    frame of a segment and unknown lives are not assigned an arbitrary length.
    """
    result = Counter()
    previous = None
    for frame in frames:
        pts = frame["video_ms"]
        if type(pts) not in (int, float) or not isfinite(pts):
            raise ValueError("Invalid PTS")
        current = {p["player_uid"]: p for p in frame["players"]}
        if len(current) != len(frame["players"]):
            raise ValueError("Duplicate player")
        if previous is not None:
            before, states = previous
            dt = pts - before["video_ms"]
            if dt <= 0 or states.keys() != current.keys():
                raise ValueError("Unordered frame or changed roster")
            if (dt <= max_gap_ms and before["valid"] and frame["valid"] and
                    before["epoch"] == frame["epoch"] and before["epoch"] is not None):
                for uid, p in states.items():
                    q = current[uid]
                    if (p["life_state"] != q["life_state"] or
                            p.get("life_segment_id") != q.get("life_segment_id")):
                        continue
                    if p["life_state"] == "alive":
                        result["alive_ms"] += dt
                        result["unlocated_ms"] += dt if p.get("position") is None else 0
                    elif p["life_state"] == "unknown":
                        result["unknown_ms"] += dt
            else:
                result["excluded_frame_ms"] += dt
        previous = frame, current
    return dict(result)
