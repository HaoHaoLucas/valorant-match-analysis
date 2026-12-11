"""Experimental weak identity evidence for unused V2 tracks.

One vote per time bin. Known assignments cannot be displaced by these votes.
"""
from bisect import bisect_left, bisect_right
from collections import defaultdict, Counter
import math


def extend_candidates(raw, tracks, batches, epochs, candidates, chosen, *, speed, speed_window, assign):
    """Solve the residual problem, retaining every initial owner and margin."""
    teams = {p["player_uid"]: p.get("team_uid") for p in raw["roster"]}
    # Use only live batches. Detection IDs in excluded replay frames can recur.
    native = {}
    for (_, samples), obs in zip(batches, raw["observations"], strict=True):
        if samples and obs.get("view_valid") and not obs.get("cut"):
            native.update((d["detection_id"], d) for d in obs["detections"])
    occupied = defaultdict(list)
    for k, (uid, _) in chosen.items():
        for s in tracks[k].samples:
            occupied[uid, epochs[uid][s.index]].append(s)
    clocks = {}
    for key, seq in occupied.items():
        seq.sort(key=lambda s: s.time)
        clocks[key] = [s.time for s in seq]
    # A retained box in a collision cannot support an isolated portrait rescue.
    diameter = raw.get("avatar_diameter_px")
    crowded = set()
    for _, samples in batches:
        for j, a in enumerate(samples):
            for b in samples[:j]:
                x, y = native[a.did].get("center_px"), native[b.did].get("center_px")
                if not diameter or x is None or y is None or math.dist(x, y) < diameter:
                    crowded.update((a.did, b.did))
    blocked = {k for k, _, _ in candidates}
    extras = []
    reasons = Counter()
    for k, tr in enumerate(tracks):
        seq = tr.samples
        if k in blocked or len(seq) < 4 or not diameter:
            continue
        bins = {}
        owner = None
        for s in seq:
            d = native[s.did]
            ranked = sorted(s.scores.items(), key=lambda item: -item[1])
            if (not ranked or d.get("center_px") is None or s.members or s.did in crowded or s.quality < .65
                    or s.visual_method != "v2_track_assignment" or d.get("mirror_candidate")):
                break
            uid, score = ranked[0]
            if (not teams[uid] or teams[uid] != d.get("visual_team_uid")
                    or owner is not None and owner != uid
                    or epochs[uid][s.index] is None
                    or epochs[uid][s.index] != epochs[uid][seq[0].index]
                    or s.eligible_uids is not None and uid not in s.eligible_uids):
                break
            owner = uid
            # Relative confidence must survive a nonzero floor for background.
            rival = ranked[1][1] if len(ranked) > 1 else 0.
            odds = score / max(.001, rival)
            if score < .01 or odds < 6:
                break
            value = s.quality * min(1., math.log(odds) / math.log(50.))
            bucket = int((s.time - seq[0].time) // 150)
            if bucket not in bins or value > bins[bucket][0]:
                bins[bucket] = value, s.did
        else:
            if len(bins) < 3 or sum(v for v, _ in bins.values()) < 1.5:
                reasons["short_or_weak"] += 1
                continue
            key = owner, epochs[owner][seq[0].index]
            ts = clocks.get(key, [])
            lo = bisect_left(ts, seq[0].time - speed_window)
            hi = bisect_right(ts, seq[-1].time + speed_window)
            if any(seq[0].time <= old.time <= seq[-1].time
                   or any(math.dist(edge.xy, old.xy) > 2 + abs(edge.time - old.time) * speed
                          for edge in (seq[0], seq[-1]))
                   for old in occupied[key][lo:hi]):
                reasons["existing_owner_conflict"] += 1
                continue
            # Below the ordinary assigned-identity margin even when uncontested.
            utility = min(.20, .05 * sum(v for v, _ in bins.values()))
            tr.support[owner] = [did for _, did in bins.values()]
            tr.confidence[owner] = utility
            extras.append((k, owner, utility))
            continue
        reasons["inconsistent_or_crowded"] += 1
    additions = assign(tracks, extras, epochs, speed_window=speed_window)
    candidates.extend(extras)
    chosen.update(additions)
    return dict(proposed=len(extras), accepted=len(additions), rejected=dict(reasons),
                accepted_tracks=sorted(int(k) for k in additions))
