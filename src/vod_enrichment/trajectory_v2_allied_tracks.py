"""Carry a frozen assignment along consecutive, unbranched allied icon detections."""

from collections import defaultdict
from itertools import groupby
import math

from .trajectory_stage1_video import build_tracklets
from .trajectory_v2_identity_conflicts import IDENTITY_MARGIN, MIN_PORTRAIT_SCORE


def _native_observations(raw):
    for obs in raw["observations"]:
        # Legacy observations may have plot coordinates only. A missing native
        # measurement breaks the chain, including if the missing box is a rival.
        rect = obs.get("roi_px")
        detections = [*obs["detections"], *obs.get("excluded_native_centers", ())]
        centers = [d.get("center_px") for d in detections]
        if (obs.get("view_valid") and not obs.get("cut") and rect and len(rect) == 4
                and all(isinstance(xy, (list, tuple)) and len(xy) == 2
                        and all(isinstance(v, (float, int)) and 0 <= v <= limit
                                for v, limit in zip(xy, rect[2:])) for xy in centers)):
            yield dict(obs, detections=detections)
        else:
            yield dict(obs, view_valid=False, roi_px=(0, 0, 0, 0), detections=[])


def extend_allied_tracks(raw, batches, epochs, points, speed, speed_window):
    diameter = raw.get("avatar_diameter_px")
    if (raw.get("minimap_team_uid") is None or not isinstance(diameter, (float, int))
            or not math.isfinite(diameter) or diameter <= 0):
        return
    samples = {s.did: s for _, batch in batches for s in batch}
    # Synthetic supplements may carry a center but cannot establish native continuity.
    native = {d["detection_id"]: d for obs in raw["observations"] for d in obs["detections"]
              if d.get("detector_score") is not None and not d.get("mirror_candidate")}
    owners = defaultdict(set)
    roots = {}
    measured_span = {}
    for uid, by_frame in points.items():
        for i, point in sorted(by_frame.items()):
            key = uid, epochs[uid][i]
            first = measured_span.get(key, (i, i))[0]
            measured_span[key] = first, i
            for did in point["observation_ids"]:
                owners[did].add(uid)
                if did not in native or point["position_source"] != "observed" or point["identity_status"] != "assigned":
                    continue
                scores = native[did].get("visual_identity_scores", {})
                score = scores.get(uid, 0)
                if (score >= MIN_PORTRAIT_SCORE and
                        score - max((v for u, v in scores.items() if u != uid), default=0) >= IDENTITY_MARGIN):
                    roots[did] = uid

    if not roots:
        return

    proposals = defaultdict(list)
    for track in build_tracklets(_native_observations(raw), max_distance_px=diameter / 3,
                                 max_gap_ms=180):
        ids = [s["detection_id"] for s in track["samples"]]
        for uid in {roots[did] for did in ids if did in roots}:
            def segment(did):
                sample = samples.get(did)
                if (did not in native or sample is None or sample.members
                        or sample.visual_method not in ("v2_track_assignment", "named_pov_evidence")
                        or sample.eligible_uids is not None and uid not in sample.eligible_uids
                        or owners[did] - {uid}
                        or any(u != uid and v >= .8 for u, v in sample.scores.items())
                        or sample.index in points[uid] and uid not in owners[did]):
                    return None
                return epochs[uid][sample.index]

            for epoch, part in groupby(ids, key=segment):
                if epoch is None:
                    continue
                span = measured_span.get((uid, epoch))
                if span is None:
                    continue
                run = []
                for did in part:
                    s = samples[did]
                    if run:
                        last = samples[run[-1]]
                        if math.dist(last.xy, s.xy) > 1 + speed * (s.time - last.time):
                            _propose(run, uid, roots, samples, span, proposals)
                            run = []
                    run.append(did)
                _propose(run, uid, roots, samples, span, proposals)

    _merge_extensions(proposals, samples, points, epochs, raw, speed, speed_window)


def _merge_extensions(proposals, samples, points, epochs, raw, speed, speed_window):
    # Two paths claiming one slot, or two identities claiming one detection,
    # carry no exclusive ownership. Never promote predictions into new roots.
    claimants = defaultdict(set)
    for (uid, _), claims in proposals.items():
        for did, _, _ in claims:
            claimants[did].add(uid)
    additions = defaultdict(dict)
    for (uid, i), claims in proposals.items():
        if len(claims) == 1:
            did, witnesses, neighbors = claims[0]
            if claimants[did] == {uid}:
                additions[uid][i] = dict(
                    position=list(samples[did].xy), position_source="tracked",
                    identity_status="ambiguous", observation_ids=[did],
                    identity_candidates=[uid], identity_support_ids=witnesses,
                    method="allied_native_track", native_neighbor_ids=neighbors,
                )

    # Extending a frozen assignment must respect the solver's motion exclusions,
    # including another claimed track immediately before or after this one.
    times = [f["video_ms"] for f in raw["frames"]]
    for uid, proposed in additions.items():
        positions = points[uid] | proposed
        ordered = sorted(positions)
        start = 0
        rejected = set()
        for offset, i in enumerate(ordered):
            while times[i] - times[ordered[start]] > speed_window:
                start += 1
            for j in ordered[start:offset]:
                if (epochs[uid][i] == epochs[uid][j] and (i in proposed or j in proposed)
                        and math.dist(positions[i]["position"], positions[j]["position"])
                        > 2 + speed * (times[i] - times[j])):
                    rejected.update((i, j))
        # A rejected link must also disconnect everything reached through it.
        by_neighbor = defaultdict(list)
        for i, point in proposed.items():
            if i not in rejected:
                for did in point["native_neighbor_ids"]:
                    by_neighbor[did].append(i)
        frontier = [did for point in points[uid].values() for did in point["observation_ids"]]
        while frontier:
            for i in by_neighbor.pop(frontier.pop(), ()):
                if i not in points[uid]:
                    points[uid][i] = proposed[i]
                    frontier.extend(proposed[i]["observation_ids"])



def _propose(run, uid, roots, samples, span, proposals):
    witnesses = next(([a, b] for a, b in zip(run, run[1:])
                      if roots.get(a) == roots.get(b) == uid), None)
    if witnesses:
        for j, did in enumerate(run):
            i = samples[did].index
            # A two-sided bracket already has independent endpoints. Only replace
            # one-sided extrapolation outside this player's measured time span.
            if i < span[0] or i > span[1]:
                neighbors = run[max(0, j - 1):j] + run[j + 1:j + 2]
                proposals[uid, i].append((did, witnesses, neighbors))
