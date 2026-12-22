"""Check whether the second box actually distinguishes a missing teammate."""

from math import dist

from .trajectory_observer_index import _root, _score
from .trajectory_surface_evidence import _ordinary


# Normalized map units. A weak withdrawn prior can only veto a proposal.
DISTANT_PRIOR = 20


def _nearby_portrait(s, uid, changes):
    """An adjacent measured identity can disambiguate a crowded pair."""
    for edge, step in ((min(changes), -1), (max(changes), 1)):
        i = edge + step
        while 0 <= i < len(s.times):
            t = s.times[i]
            dt = abs(t - s.times[edge])
            # Withheld priors have a break on every blank. Check real
            # boundaries separately before trusting an observed portrait.
            p = s.player(t, uid)
            if (
                dt > 2500
                or abs(t - s.times[i - step]) > 120
                or not s.continuous([t], uid)
                or p.get("life_segment_id") != changes[edge].get("life_segment_id")
                or s.player(s.times[max(i, i - step)], uid).get("boundary_reason")
            ):
                break
            if _root(s, t, uid):
                if dist(p["position"], changes[edge]["position"]) <= 3 + 0.008 * dt:
                    return True
                break
            i += step
    return False


def distant_prior(s, uid, t, xy, radius):
    """A withdrawn location is a warning, never a positive identity anchor."""
    old = s.dets.get(s.player(t, uid).get("rejected_prior_id"))
    return bool(
        old and _score(old[1], uid) < 0.5 and dist(old[1]["center_plot"], xy) > radius
    )


def _competing_portraits(s, uid, changes):
    # A distant unassigned portrait competes even if team assignment failed.
    # Require three nearby readings at distinct native timestamps.
    rivals = []
    for i in sorted(changes):
        t = s.times[i]
        for box in s.obs.get(t, {}).get("detections", ()):
            if (
                box.get("detector_score", 0) < 0.5
                or not _ordinary(box)
                or box.get("visual_team_uid") not in (None, s.teams[uid])
                or s.owners.get(box["detection_id"])
                or dist(changes[i]["position"], box["center_plot"]) <= 6
                or _score(box, uid) < 0.05
                or any(_score(box, w) >= _score(box, uid) for w in s.teams if w != uid)
            ):
                continue
            point = box["center_plot"]
            rivals = [(stamp, q) for stamp, q in rivals if t - stamp <= 1200]
            # A stationary duplicate of a different marker is not a track.
            close = [
                (stamp, dist(point, q))
                for stamp, q in rivals
                if stamp < t and dist(point, q) <= 4
            ]
            if len({stamp for stamp, _ in close}) >= 2 and any(
                d >= 1 for _, d in close
            ):
                return True
            rivals.append((t, point))
    return False


def ambiguous_pair(s, uid, changes, contacts):
    """Do not infer identity from proximity alone when native evidence conflicts."""
    if not changes or not contacts or _nearby_portrait(s, uid, changes):
        return False
    others = [w for w in s.teams if w != uid and s.teams[w] == s.teams[uid]]
    crowded = third_votes = duplicates = 0
    for t, xy, ids, peer, *_ in contacts:
        box = s.dets[ids[0]][1]
        front = s.player(t, peer).get("position")
        if _score(box, uid) >= 0.5:
            return False
        if not front:
            continue
        closer = [
            w
            for w in others
            if w != peer
            and (point := s.player(t, w).get("position"))
            and dist(point, xy) < dist(front, xy)
        ]
        crowded += bool(closer)
        third_votes += any(
            _score(box, w) > max(_score(box, peer), _score(box, uid)) for w in closer
        )
        duplicates += _score(box, peer) > 0.7 and _score(box, uid) < 0.05
    if _competing_portraits(s, uid, changes):
        return True
    if len(contacts) < 5:
        return False
    # Treat a persistent third teammate inside the pair as conflicting
    # geometry. Repeated foreground portraits need a larger discrepancy.
    if crowded == len(contacts) and 3 * third_votes >= len(contacts):
        radius = 8
    elif duplicates >= 0.85 * len(contacts):
        radius = DISTANT_PRIOR
    else:
        return False
    return all(
        distant_prior(s, uid, s.times[i], p["position"], radius)
        for i, p in changes.items()
    )
