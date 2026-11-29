"""Withhold a player's route while distant native portraits claim the same identity."""

from collections import defaultdict
from itertools import combinations
import math


MIN_PORTRAIT_SCORE = .8
IDENTITY_MARGIN = .25


def _native_votes(i, samples, obs, epochs):
    votes = defaultdict(list)
    alternatives = defaultdict(list)
    selected = {}
    by_id = {s.did: s for s in samples}
    for det in obs["detections"]:
        sample = by_id.get(det["detection_id"])
        if sample is None or sample.members:
            continue
        if sample.visual_method == "named_pov_evidence":
            uid = det["named_pov_evidence"]["player_uid"]
            if (obs.get("pov_nameplate", {}).get("player_uid") == uid
                    and sample.eligible_uids == {uid} and epochs[uid][i] is not None):
                selected[uid] = det
            continue
        if sample.visual_method != "v2_track_assignment" or det.get("mirror_candidate"):
            continue
        visual = det.get("visual_identity_scores", {})
        for uid, score in visual.items():
            if (score > MIN_PORTRAIT_SCORE - IDENTITY_MARGIN and uid in epochs and epochs[uid][i] is not None
                    and (sample.eligible_uids is None or uid in sample.eligible_uids)):
                alternatives[uid].append((score, det))
        ranked = sorted(visual.items(), key=lambda pair: -pair[1])
        if not ranked:
            continue
        uid, score = ranked[0]
        runner = ranked[1][1] if len(ranked) > 1 else 0
        if (score >= MIN_PORTRAIT_SCORE and score - runner >= IDENTITY_MARGIN and uid in epochs and epochs[uid][i] is not None
                and (sample.eligible_uids is None or uid in sample.eligible_uids)):
            votes[uid].append(det)
    return votes, alternatives, selected


def apply_identity_conflicts(raw, batches, epochs, anchors, max_gap_ms, speed):
    """Split assignment epochs before ownership, interpolation or extrapolation."""
    # On two-team observer maps, team ambiguity gives the same portrait a
    # different meaning. The abstention rule was validated on allied minimaps.
    if raw.get("minimap_team_uid") is None:
        return {}
    diameter = raw.get("avatar_diameter_px")
    all_uids = frozenset(epochs)
    unresolved = {}
    pending = {}
    intervals = defaultdict(list)
    recoveries = {}

    def distant(left, right):
        if diameter and left.get("center_px") is not None and right.get("center_px") is not None:
            return math.dist(left["center_px"], right["center_px"]) > 2 * diameter
        # Older raw files only guarantee registered plot coordinates.
        return math.dist(left["center_plot"], right["center_plot"]) > 2 + max_gap_ms * speed

    for (i, samples), obs in zip(batches, raw["observations"], strict=True):
        votes, alternatives, selected = _native_votes(i, samples, obs, epochs)
        for uid in unresolved.keys() | votes.keys():
            candidates = votes.get(uid, [])
            if uid not in selected and any(distant(a, b) for a, b in combinations(candidates, 2)):
                unresolved.setdefault(uid, i)
                pending.pop(uid, None)
                continue
            if uid not in unresolved:
                continue
            winner = selected.get(uid)
            if winner is None:
                if len(candidates) != 1:
                    pending.pop(uid, None)
                    continue
                current = candidates[0]
                # A rival dipping just below the opening threshold is still a rival.
                score = current["visual_identity_scores"][uid]
                if any(score - rival < IDENTITY_MARGIN and distant(current, det)
                       for rival, det in alternatives[uid]):
                    pending.pop(uid, None)
                    continue
                previous = pending.get(uid)
                pending[uid] = (i, obs["video_ms"], current)
                if previous is None:
                    continue
                j, t, prior = previous
                dt = obs["video_ms"] - t
                if (epochs[uid][j] != epochs[uid][i] or dt > max_gap_ms or distant(prior, current)
                        or math.dist(prior["center_plot"], current["center_plot"]) > 1 + dt * speed):
                    continue
                winner = current
            intervals[uid].append((unresolved.pop(uid), i))
            pending.pop(uid, None)
            recoveries[uid, i] = winner["detection_id"]
            # A distant, weaker track cannot take the newly established identity.
            for sample in samples:
                if sample.did == winner["detection_id"]:
                    sample.eligible_uids = frozenset({uid})
                else:
                    eligible = sample.eligible_uids if sample.eligible_uids is not None else all_uids
                    sample.eligible_uids = eligible - {uid}
                    if uid in sample.members:
                        sample.members = tuple(u for u in sample.members if u != uid)

    for uid, start in unresolved.items():
        intervals[uid].append((start, len(epochs[uid])))
    blocked = defaultdict(set)
    for uid, spans in intervals.items():
        sequence = epochs[uid]
        for index, (start, end) in enumerate(spans):
            for i in range(start, end):
                if sequence[i] is not None:
                    blocked[uid].add(i)
                    sequence[i] = None
            next_start = spans[index + 1][0] if index + 1 < len(spans) else len(sequence)
            for i in range(end, next_start):
                if sequence[i] is not None:
                    sequence[i] = max(end, sequence[i])
        original = []
        for key in list(anchors):
            if key[0] == uid:
                original.extend(anchors.pop(key))
        for sample in original:
            epoch = sequence[sample.index]
            if epoch is not None and recoveries.get((uid, sample.index), sample.did) == sample.did:
                anchors[uid, epoch].append(sample)
    return blocked
