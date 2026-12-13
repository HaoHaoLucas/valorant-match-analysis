"""Screen isolated off-map measurements after exclusive assignment."""

from bisect import bisect_left, bisect_right
from math import dist

from .alignment import valid_minimap_frame


def _flanked(indices, items, times, epochs, edge, direction):
    """Require a second, named anchor on the outside of each flank."""
    pos = bisect_left(indices, edge) + direction
    while 0 <= pos < len(indices):
        i = indices[pos]
        if abs(times[i] - times[edge]) > 350 or epochs[i] != epochs[edge]:
            break
        pt = items[i]
        if pt["position_source"] == "observed" and pt["identity_status"] == "assigned":
            return True
        pos += direction
    return False


def reject_weak_tracks(
    raw, tracks, chosen, points, times, rows, epochs, blocked, surface
):
    """Remove only unsupported weak measurements that admit a normal V2 bridge.

    Keep assignment margins and all other players fixed. Inspect the entire
    unmodified solution before removing any points. The normal dense writer
    then owns the estimate, its uncertainty and support IDs.
    """
    from .trajectory_v2 import dense_state, minimap_players

    if surface is None or minimap_players(raw) is not None:
        return []
    invalid = [
        tick["video_ms"]
        for tick in raw["observations"]
        if tick.get("cut") or not valid_minimap_frame(tick)
    ]
    indices = {uid: sorted(items) for uid, items in points.items()}
    rejected = []
    for k, (uid, _) in chosen.items():
        seq = tracks[k].samples
        if not 1 <= len(seq) <= 3 or seq[-1].time - seq[0].time > 250:
            continue
        items = points[uid]
        if not all(
            s.visual_method == "v2_track_assignment"
            and not s.members
            and s.eligible_uids is None
            and max(s.scores.values(), default=0) < 0.8
            and items[s.index]["identity_status"] == "ambiguous"
            and items[s.index]["position_source"] == "tracked"
            and surface.distance_at(s.xy) > 1.5
            for s in seq
        ):
            continue
        keys = indices[uid]
        start = bisect_left(keys, seq[0].index)
        end = bisect_right(keys, seq[-1].index)
        if not start or end == len(keys) or keys[start:end] != [s.index for s in seq]:
            continue
        a, b = keys[start - 1], keys[end]
        epoch = epochs[uid][a]
        if (
            epoch is None
            or times[b] - times[a] > 5000
            or any(times[a] <= t <= times[b] for t in invalid)
            or any(
                epochs[uid][i] != epoch
                or rows[i][uid]["life_state"] != "alive"
                or i in blocked.get(uid, ())
                or not valid_minimap_frame(raw["frames"][i])
                for i in range(a, b + 1)
            )
        ):
            continue
        if not all(
            items[i]["identity_status"] == "assigned"
            and surface.distance_at(items[i]["position"]) <= 0.55
            and _flanked(keys, items, times, epochs[uid], i, direction)
            for i, direction in ((a, -1), (b, 1))
        ):
            continue
        left, right = items[a]["position"], items[b]["position"]
        if (
            dist(left, right) > 10
            or min(dist(left, seq[0].xy), dist(right, seq[-1].xy)) < 10
        ):
            continue
        # dense_state checks speed, obstacles and native-neighbor constraints.
        bridge = dense_state(
            seq[0].index, times, {}, [a, b], {a: items[a], b: items[b]}, epoch, surface
        )
        if bridge["position_source"] != "interpolated":
            continue
        rejected.append(
            dict(
                player_uid=uid,
                track=k,
                start_ms=times[a],
                end_ms=times[b],
                observation_ids=[s.did for s in seq],
                support_ids=bridge["support_ids"],
            )
        )
    for record in rejected:
        for s in tracks[record["track"]].samples:
            del points[record["player_uid"]][s.index]
    return rejected
