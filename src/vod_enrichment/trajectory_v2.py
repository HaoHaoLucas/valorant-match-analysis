"""Offline route recovery from round-local detector observations (plot units, ms)."""

from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from .agent_names import agent_key
from .trajectory_v2_allied_tracks import extend_allied_tracks
from .trajectory_v2_identity_conflicts import apply_identity_conflicts
from .trajectory_route_appearance import nonlive_frame, valid


SPEED = 0.018  # plot units per millisecond, as in trajectory_routes.SPEED
MAX_SAMPLE_GAP = 350
MAX_OBSERVER_PRIOR_MS = 5000
ANCHOR_WINDOW = 1200
SPEED_EXCLUSION_WINDOW = 350
SCORE_MODES = (
    "legacy",
    "legacy_quality",
    "frame_mean",
    "weighted_mean",
    "frame_sum",
    "weighted_sum",
)


@dataclass
class Sample:
    index: int
    time: float
    xy: tuple
    did: str
    scores: dict
    members: tuple
    group_support: tuple = ()
    visual_method: str = "v2_track_assignment"
    quality: float = 1.0
    eligible_uids: frozenset[str] | None = None


@dataclass
class Track:
    samples: list = field(default_factory=list)
    support: dict = field(default_factory=dict)
    confidence: dict = field(default_factory=dict)


def movement_boundaries(raw, times, lookup, roster):
    """Yield the first native frame on each side of an interpolation barrier."""
    rid = raw["frames"][0]["round_uid"]
    for key, confirmed in (("visual_relocations", True), ("possible_visual_relocations", False)):
        for event in raw.get(key, ()):
            uid = event.get("player_uid")
            end = lookup.get(event.get("video_ms"))
            start = lookup.get(event.get("previous_video_ms"))
            if (event.get("verified") is not confirmed or not event.get("evidence_id")
                    or not raw.get("asset_id") or event.get("asset_id") != raw["asset_id"]
                    or event.get("round_uid") != rid or uid not in roster or end is None):
                raise ValueError("Unverified or misaligned native relocation")
            if not confirmed and (event.get("kind") != "possible_visual_relocation"
                                  or start is None or start >= end):
                raise ValueError("Invalid native relocation interval")
            # Older verified events may carry only the arrival. Where both
            # witnesses exist, isolate the transit from either measured side.
            if start is not None and start + 1 < end:
                yield uid, times[start + 1]
            yield uid, times[end]


def minimap_players(raw):
    """Return eligible position identities, or None for an unrestricted minimap."""
    team = raw.get("minimap_team_uid")
    if team is None:
        return None
    eligible = {p["player_uid"] for p in raw["roster"] if p.get("team_uid") == team}
    if not isinstance(team, str) or not team or not eligible:
        raise ValueError("minimap_team_uid must name a team in the round roster")
    return eligible


def withhold_outside_minimap(frames, eligible, rejected_ids=()):
    if eligible is None:
        return
    life_fields = {"player_uid", "life_state", "life_segment_id", "life_source",
                   "life_before_feed", "life_observed_at_ms", "killfeed_video_ms", "verified_life_return"}
    for frame in frames:
        for player in frame["players"]:
            if (player["player_uid"] not in eligible
                    or any(did in rejected_ids for did in player.get("observation_ids", ()))):
                life = {key: player[key] for key in life_fields if key in player}
                player.clear()
                player.update(life, position=None, position_source=None,
                              identity_status="unassigned", observation_ids=[])


def minimap_detection_filter(raw, scope):
    if scope is None:
        return None
    team = raw["minimap_team_uid"]
    agent_teams = defaultdict(set)
    for player in raw["roster"]:
        agent_teams[agent_key(player.get("agent"))].add(player.get("team_uid"))
    unique = {p["player_uid"] for p in raw["roster"]
              if p.get("agent") and len(agent_teams[agent_key(p["agent"])]) == 1}

    def admits(det):
        if "native_arc_evidence" in det:
            return det["native_arc_evidence"].get("team_uid") == team
        visual_team = det.get("visual_team_uid")
        if visual_team is not None:
            return visual_team == team
        if det.get("mirror_candidate"):
            return False
        scores = det.get("visual_identity_scores", det.get("identity_scores", {}))
        ranked = sorted(scores, key=scores.get, reverse=True)
        if not ranked:
            return False
        uid = ranked[0]
        runner = scores[ranked[1]] if len(ranked) > 1 else 0
        return uid in scope and uid in unique and scores[uid] >= .8 and scores[uid] - runner >= .25

    return admits


def pov_eligibility(observation, roster):
    """Restrict measured centers only when nameplate and unique selection agree."""
    uid = observation.get("pov_nameplate", {}).get("player_uid")
    if uid not in roster:
        return {}
    markers = [d for d in observation["detections"] if d.get("named_pov_evidence", {}).get("player_uid") == uid]
    if len(markers) != 1:
        return {}
    others = frozenset(roster) - {uid}
    return {d["detection_id"]: frozenset({uid}) if d is markers[0] else others
            for d in observation["detections"]}


def detection_eligibility(observation, roster):
    """Intersect per-box exclusions with the independent POV restriction.

    Assignment, team fill and occlusion support must agree. An eligibility
    change splits the V2 track so neighboring votes cannot undo an exclusion.
    """
    eligible = pov_eligibility(observation, roster)
    for detection in observation["detections"]:
        denied = detection.get("suppressed_uids", ())
        if not denied:
            continue
        if not isinstance(denied, (list, tuple)) or any(u not in roster for u in denied):
            raise ValueError("Invalid suppressed player list")
        did = detection["detection_id"]
        eligible[did] = eligible.get(did, frozenset(roster)).difference(denied)
    return eligible


def prepare(raw, *, pure_scores=False):
    frames = raw["frames"]
    roster = [p["player_uid"] for p in raw["roster"]]
    scope = minimap_players(raw)
    admits = minimap_detection_filter(raw, scope)
    if not frames or not roster or len(set(roster)) != len(roster):
        raise ValueError("Expected a round and distinct roster members")
    if raw.get("coordinate_space") != "plot_percent":
        raise ValueError("Expected registered plot_percent evidence")
    times = [f["video_ms"] for f in frames]
    if not all(math.isfinite(t) for t in times) or any(
        a >= b for a, b in zip(times, times[1:])
    ):
        raise ValueError("Frame timestamps must increase strictly")
    rid = frames[0]["round_uid"]
    lookup = dict(zip(times, range(len(times))))
    epochs = {uid: [] for uid in roster}
    views = []
    previous = {}
    rows = []
    events = defaultdict(set)
    for uid, t in movement_boundaries(raw, times, lookup, roster):
        events[t].add(uid)
    movement = defaultdict(int)
    for i, f in enumerate(frames):
        players = {p["player_uid"]: p for p in f["players"]}
        if (
            f["round_uid"] != rid
            or set(players) != set(roster)
            or len(f["players"]) != len(roster)
        ):
            raise ValueError("Expected one round with a complete native roster")
        visible = valid(f)
        contiguous = i > 0 and times[i] - times[i - 1] <= MAX_SAMPLE_GAP
        views.append(
            views[-1]
            if visible
            and contiguous
            and valid(frames[i - 1])
            else i
        )
        for uid, p in players.items():
            movement[uid] += uid in events[f["video_ms"]]
            dead = p["life_state"] == "dead"
            boundary = movement[uid], views[-1], dead
            # Missing HUD metadata can occur anywhere within the same life.
            segment = p.get("life_segment_id")
            last_boundary, known_segment, epoch = previous.get(uid, (None, None, i))
            if boundary != last_boundary:
                known_segment, epoch = None, i
            elif (
                segment is not None
                and known_segment is not None
                and segment != known_segment
            ):
                epoch = i
            epochs[uid].append(epoch if visible and not dead and (scope is None or uid in scope) else None)
            previous[uid] = (
                boundary,
                segment if segment is not None else known_segment,
                epoch,
            )
        rows.append(players)
    seen = set()
    anchors = defaultdict(list)
    batches = []
    last = -math.inf
    for o in raw["observations"]:
        t = o["video_ms"]
        if o.get("round_uid", rid) != rid or t not in lookup or t <= last:
            raise ValueError("Unordered or unaligned round evidence")
        last = t
        i = lookup[t]
        direct = {}
        for uid, p in rows[i].items():
            if (
                epochs[uid][i] is not None
                and p.get("position_source") == "observed"
                and p.get("identity_status") == "assigned"
            ):
                for did in p.get("observation_ids", []):
                    direct.setdefault(did, set()).add(uid)
        samples = []
        pov = detection_eligibility(o, roster)
        if (
            any(epochs[u][i] is not None for u in roster)
            and o.get("view_valid")
            and not o.get("cut")
        ):
            for det in o["detections"]:
                did = det["detection_id"]
                if did in seen:
                    raise ValueError("Duplicate detection ID")
                seen.add(did)
                xy = tuple(det["center_plot"])
                if len(xy) != 2 or not all(
                    math.isfinite(v) and 0 <= v <= 100 for v in xy
                ):
                    continue
                scores = dict(det.get("identity_scores", {}))
                if pure_scores:
                    scores = dict(det.get("visual_identity_scores", scores))
                quality = float(
                    det.get("quality_weight", det.get("detector_score", 1.0))
                )
                if not 0 <= quality <= 1:
                    raise ValueError("Invalid visual evidence quality")
                members = tuple(sorted(set(det.get("shared_uids", []))))
                if (
                    set(scores) - set(roster)
                    or set(members) - set(roster)
                    or any(not 0 <= v <= 1 for v in scores.values())
                    or len(members) == 1
                ):
                    raise ValueError("Invalid named evidence")
                if admits is not None and not admits(det):
                    continue
                owners = direct.get(did, set())
                if "identity_scores" not in det and len(owners) == 1:
                    scores[next(iter(owners))] = 1.0
                team = det.get("native_arc_evidence", {}).get("team_uid")
                eligible = None
                if team is not None:
                    eligible = frozenset(
                        p["player_uid"]
                        for p in raw["roster"]
                        if p.get("team_uid") == team
                    )
                    if not eligible or not set(members).issubset(eligible):
                        raise ValueError(
                            "Arc team conflicts with round roster or shared members"
                        )
                    scores = {u: v for u, v in scores.items() if u in eligible}
                if did in pov:
                    eligible = pov[did] if eligible is None else pov[did] & eligible
                    if not eligible or any(u not in eligible for u in members):
                        continue
                    scores = {u: v for u, v in scores.items() if u in eligible}
                method = next(
                    (
                        name
                        for name in (
                            "named_pov_evidence",
                            "casualty_evidence",
                            "native_portrait_evidence",
                            "native_arc_evidence",
                        )
                        if name in det
                    ),
                    "v2_track_assignment",
                )
                s = Sample(
                    i,
                    t,
                    xy,
                    did,
                    scores,
                    members,
                    visual_method=method,
                    quality=quality,
                    eligible_uids=eligible,
                )
                samples.append(s)
                ranked = sorted(scores.items(), key=lambda p: -p[1])
                if ranked and not members:
                    uid, score = ranked[0]
                    runner = ranked[1][1] if len(ranked) > 1 else 0.0
                    if (
                        score >= 0.8
                        and score - runner >= 0.25
                        and epochs[uid][i] is not None
                    ):
                        anchors[uid, epochs[uid][i]].append(s)
        batches.append((i, samples))
    return roster, times, rows, epochs, views, batches, anchors


def bracketed_groups(batches, epochs, anchors, roster):
    """Propose capacity only from original named observations on both sides."""
    clocks = {key: [s.time for s in seq] for key, seq in anchors.items()}
    for index, samples in batches:
        if not samples:
            continue
        time = samples[0].time
        members = defaultdict(set)
        witnesses = defaultdict(set)
        for uid in roster:
            key = uid, epochs[uid][index]
            if key not in anchors:
                continue
            seq = anchors[key]
            j = bisect_left(clocks[key], time)
            if j < len(seq) and seq[j].time == time:
                members[seq[j].did].add(uid)
                continue
            if j == 0 or j == len(seq):
                continue
            before, after = seq[j - 1 : j + 1]
            if after.time - before.time > 2 * ANCHOR_WINDOW:
                continue
            nearby = [
                s
                for s in samples
                if not s.members
                and (s.eligible_uids is None or uid in s.eligible_uids)
                and max(math.dist(s.xy, edge.xy) for edge in (before, after)) <= 1.5
            ]
            if len(nearby) == 1:
                members[nearby[0].did].add(uid)
                witnesses[nearby[0].did].update((before.did, after.did))
        for sample in samples:
            if not sample.members and len(members[sample.did]) > 1:
                sample.members = tuple(sorted(members[sample.did]))
                sample.group_support = tuple(sorted(witnesses[sample.did]))


def build_tracks(batches, views, epochs, *, max_duration_ms=ANCHOR_WINDOW):
    tracks = []
    previous = []
    last_view = None
    for i, samples in batches:
        # Shared observations have explicit member evidence and one seat per member.
        boundary = (views[i], tuple(seq[i] for seq in epochs.values()))
        regular = [s for s in samples if not s.members]
        links = defaultdict(list)
        incoming = defaultdict(list)
        for j, s in enumerate(regular):
            for tr in previous if boundary == last_view else ():
                end = tr.samples[-1]
                dt = s.time - end.time
                if (
                    dt <= MAX_SAMPLE_GAP
                    and end.eligible_uids == s.eligible_uids
                    and s.time - tr.samples[0].time <= max_duration_ms
                    and math.dist(end.xy, s.xy) <= 1.0 + SPEED * dt
                ):
                    links[j].append(tr)
                    incoming[id(tr)].append(j)
        current = []
        for j, s in enumerate(regular):
            if len(links[j]) == 1 and len(incoming[id(links[j][0])]) == 1:
                tr = links[j][0]
            else:
                tr = Track()
                tracks.append(tr)
            tr.samples.append(s)
            current.append(tr)
        for s in samples:
            for uid in s.members:
                tracks.append(
                    Track(
                        [
                            Sample(
                                i,
                                s.time,
                                s.xy,
                                s.did,
                                {uid: 1.0},
                                s.members,
                                s.group_support,
                                s.visual_method,
                                s.quality,
                            )
                        ]
                    )
                )
        previous, last_view = current, boundary
    return tracks


def score_tracks(tracks, roster, epochs, anchors, *, weighted=False):
    anchor_times = {k: [s.time for s in seq] for k, seq in anchors.items()}
    candidates = []
    for k, tr in enumerate(tracks):
        first, last = tr.samples[0], tr.samples[-1]
        for uid in roster:
            epoch = epochs[uid][first.index]
            if (
                (first.eligible_uids is not None and uid not in first.eligible_uids)
                or epoch is None
                or epochs[uid][last.index] != epoch
            ):
                continue
            named = [
                s.scores.get(uid, 0.0) * (s.quality if weighted else 1.0)
                for s in tr.samples
                if s.scores
            ]
            score = sum(named) / len(named) if named else 0.0
            support_ids = [s.did for s in tr.samples if s.scores.get(uid, 0.0) > 0.0]
            if first.members:
                support_ids.extend(first.group_support)
                if not score:
                    continue
            else:
                # Only original measurements vote. Inspect both ends across a collision.
                nearby = anchors.get((uid, epoch), [])
                ts = anchor_times.get((uid, epoch), [])
                support = []
                for edge, idx in (
                    (first, bisect_left(ts, first.time) - 1),
                    (last, bisect_left(ts, last.time + 1e-6)),
                ):
                    if 0 <= idx < len(ts):
                        other = nearby[idx]
                        dt = abs(edge.time - other.time)
                        distance = math.dist(edge.xy, other.xy)
                        if dt <= ANCHOR_WINDOW and distance <= 1.0 + dt * SPEED:
                            support_ids.append(other.did)
                            support.append(
                                math.exp(-distance / (1.0 + dt * 0.004) - dt / 1600)
                            )
                score += 0.5 * sum(support)
            if score > 0.22:
                candidates.append((k, uid, score - 0.22))
                tr.support[uid] = sorted(set(support_ids))
    return candidates


def frame_evidence(sample, uid, sequence, times, *, single_detection=False):
    """A frame's support is independent of the boundaries of its track."""
    p = sample.scores.get(uid, 0.0)
    witnesses = [sample.did] if p > 0 else []
    # An isolated detector box has no repeated measurement to corroborate
    # a weak portrait. Let nearby independent anchors vote when it falls
    # below the admission threshold after accounting for detection quality.
    if (single_detection and not sample.members and sample.visual_method == "v2_track_assignment"
            and p < 0.8 and p * sample.quality <= 0.22):
        p *= sample.quality
    if sample.members or p >= 0.22 or max(sample.scores.values(), default=0.0) >= 0.8:
        return p, witnesses
    j = bisect_left(times, sample.time)
    support = 0.0
    for neighbour in sequence[max(0, j - 1) : j + 1]:
        dt = abs(sample.time - neighbour.time)
        distance = math.dist(sample.xy, neighbour.xy)
        if dt and dt <= ANCHOR_WINDOW and distance <= 1.0 + SPEED * dt:
            support += 0.5 * math.exp(-distance / (1.0 + dt * 0.004) - dt / 1600.0)
            witnesses.append(neighbour.did)
    return max(p, support), witnesses


def frame_candidates(tracks, roster, epochs, anchors, *, additive, weighted):
    """Score the same native evidence once per frame, charging each admitted track once."""
    clocks = {key: [s.time for s in seq] for key, seq in anchors.items()}
    candidates = []
    for k, track in enumerate(tracks):
        first, last = track.samples[0], track.samples[-1]
        for uid in roster:
            epoch = epochs[uid][first.index]
            if (
                epoch is None
                or epochs[uid][last.index] != epoch
                or (first.members and uid not in first.scores)
                or (first.eligible_uids is not None and uid not in first.eligible_uids)
            ):
                continue
            key = uid, epoch
            total = mass = 0.0
            support = set(first.group_support)
            for sample in track.samples:
                p, ids = frame_evidence(
                    sample, uid, anchors.get(key, ()), clocks.get(key, ()),
                    single_detection=weighted and len(track.samples) == 1,
                )
                weight = sample.quality if weighted else 1.0
                total += weight * (p - 0.22)
                mass += weight
                support.update(ids)
            utility = (total if additive else total / len(track.samples)) - 0.05
            if utility > 0 and mass > 0:
                candidates.append((k, uid, utility))
                track.support[uid] = sorted(support)
                # Keep the displayed identity margin independent of track duration.
                track.confidence[uid] = total / mass
    return candidates


def assign(
    tracks, candidates, epochs, *, speed_window=SPEED_EXCLUSION_WINDOW, diagnostics=None
):
    """Maximum-weight exclusive track ownership, including an unclaimed option."""
    if not candidates:
        if diagnostics is not None:
            diagnostics.update(constraint_rows=0, nonzeros=0, variables=0)
        return {}
    by_track, by_uid = defaultdict(list), defaultdict(list)
    rr, cc = [], []

    def exclusive(cols):
        if len(cols) > 1:
            row = rr[-1] + 1 if rr else 0
            rr.extend([row] * len(cols))
            cc.extend(cols)

    for col, (k, uid, _) in enumerate(candidates):
        by_track[k].append(col)
        by_uid[uid].append(col)
    for cols in by_track.values():
        exclusive(cols)
    for uid, cols in by_uid.items():
        recent = []
        for col in sorted(cols, key=lambda c: tracks[candidates[c][0]].samples[0].time):
            seq = tracks[candidates[col][0]].samples
            first = seq[0]
            recent = [
                (prev, end)
                for prev, end in recent
                if first.time - end.time <= speed_window
            ]
            occupied = [col]
            for prev, end in recent:
                dt = first.time - end.time
                if dt <= 0:
                    occupied.append(prev)
                elif (
                    epochs[uid][first.index] == epochs[uid][end.index]
                    and math.dist(first.xy, end.xy) > 2.0 + dt * SPEED
                ):
                    exclusive([col, prev])
            exclusive(occupied)
            recent.append((col, seq[-1]))
    row_count = rr[-1] + 1 if rr else 0
    variable_count = len(candidates)
    # HiGHS can spend hours merging implied cliques in dense conflict graphs.
    # The explicit exclusivity rows already enforce those conflicts.
    use_presolve = row_count < max(50_000, 64 * variable_count)
    options = {"mip_rel_gap": 0.001}
    if not use_presolve:
        options["presolve"] = False
    if diagnostics is not None:
        diagnostics.update(
            constraint_rows=row_count,
            nonzeros=len(rr),
            variables=variable_count,
            milp_presolve=use_presolve,
        )
    constraints = None
    if row_count:
        matrix = coo_matrix(
            (np.ones(len(rr)), (rr, cc)), shape=(row_count, variable_count)
        ).tocsr()
        constraints = LinearConstraint(matrix, 0, 1)
    weights = np.array([v for _, _, v in candidates])
    result = milp(
        -weights,
        integrality=np.ones(variable_count),
        bounds=Bounds(0, 1),
        constraints=constraints,
        options=options,
    )
    if not result.success:
        raise RuntimeError(f"Round identity optimization failed: {result.message}")
    chosen = {}
    for col in np.flatnonzero(result.x > 0.5):
        k, uid, score = candidates[col]
        confidence = tracks[k].confidence
        score = confidence.get(uid, score)
        rival = max(
            (
                confidence.get(candidates[c][1], weights[c])
                for c in by_track[k]
                if c != col
            ),
            default=0.0,
        )
        chosen[k] = uid, score - rival
    return chosen


def measured_points(tracks, candidates, chosen):
    points = defaultdict(dict)
    alternatives = defaultdict(dict)
    identities = defaultdict(list)
    for k, uid, weight in candidates:
        identities[k].append(uid)
        for s in tracks[k].samples:
            alternatives[uid, s.index][k] = tracks[k].confidence.get(uid, weight)
    for k, (uid, margin) in chosen.items():
        for s in tracks[k].samples:
            local = alternatives[uid, s.index]
            competing = max((v for tr, v in local.items() if tr != k), default=0.0)
            clear = min(margin, local[k] - competing) > 0.25
            named = s.scores.get(uid, 0.0) >= 0.8
            conflicting = any(v >= 0.8 for u, v in s.scores.items() if u != uid)
            source = "group_shared" if s.members else "observed" if named else "tracked"
            status = (
                "assigned"
                if clear
                and not conflicting
                and not s.members
                and s.visual_method != "native_arc_evidence"
                else "ambiguous"
            )
            points[uid][s.index] = dict(
                position=list(s.xy),
                position_source=source,
                identity_status=status,
                observation_ids=[s.did],
                identity_support_ids=tracks[k].support[uid],
                method=s.visual_method,
                identity_candidates=list(s.members)
                if s.members
                else sorted(identities[k]),
            )
    return points


def _unknown_position():
    return dict(position=None, position_source=None, identity_status="unassigned", observation_ids=[])


def withhold_unsupported_priors(routes):
    """Expire one-sided identity hypotheses after team paths and movement evidence have had their turn."""
    teams = {p["player_uid"]: p.get("team_uid") for p in routes.get("roster", ())}
    weak = {}
    pending = []
    frames = routes["frames"]
    for i, frame in enumerate(frames):
        for slot, p in enumerate(frame["players"]):
            method = p.get("method")
            if method == "v2_last_or_next_location" and p["position_source"] == "prior_only":
                pending.append((i, slot, p))
            if method != "v2_track_assignment" or len(p["observation_ids"]) != 1:
                continue
            alone = p["position_source"] == "tracked" and p.get("identity_support_ids") == p["observation_ids"]
            sides = {teams.get(uid) for uid in p.get("identity_candidates", ())} - {None}
            if alone or (p["identity_status"] == "ambiguous" and len(sides) > 1):
                weak[slot, p["observation_ids"][0]] = frame["video_ms"]
    count = 0
    for i, slot, p in pending:
        ids = p.get("support_ids", ())
        time = weak.get((slot, ids[0])) if len(ids) == 1 else None
        if time is None or abs(frames[i]["video_ms"] - time) <= MAX_SAMPLE_GAP:
            continue
        p.update(_unknown_position(), method="unsupported_identity_prior", break_before=True)
        p.pop("support_ids", None)
        p.pop("uncertainty", None)
        p.pop("conditional_alive", None)
        if i + 1 < len(frames):
            frames[i + 1]["players"][slot]["break_before"] = True
        count += 1
    return count


def withhold_expired_observer_priors(routes, raw):
    """Apply the observer hold limit after video repairs have used the original route."""
    if raw.get("minimap_team_uid") is not None:
        return 0
    # prepare only guarantees unique detection IDs for batches with a live epoch.
    live_times = {
        frame["video_ms"]
        for frame in raw["frames"]
        if valid(frame) and any(p["life_state"] != "dead" for p in frame["players"])
    }
    anchor_times = {
        d["detection_id"]: observation["video_ms"]
        for observation in raw["observations"]
        if observation["video_ms"] in live_times and observation.get("view_valid") and not observation.get("cut")
        for d in observation["detections"]
    }
    frames = routes["frames"]
    count = 0
    for i, frame in enumerate(frames):
        for slot, p in enumerate(frame["players"]):
            if p.get("method") != "v2_last_or_next_location" or p["position_source"] != "prior_only":
                continue
            # dense_state holds a single detector observation in either direction.
            anchor_id, = p["support_ids"]
            age = abs(frame["video_ms"] - anchor_times[anchor_id])
            if age <= MAX_OBSERVER_PRIOR_MS:
                continue
            p.update(_unknown_position(), method="expired_observer_prior", break_before=True,
                     rejected_prior_id=anchor_id)
            for key in ("uncertainty", "conditional_alive", "support_ids"):
                p.pop(key, None)
            if i + 1 < len(frames):
                frames[i + 1]["players"][slot]["break_before"] = True
            count += 1
    return count


def dense_state(i, times, bridge_cache, indices, points, epoch, surface, *, max_prior_ms=None):
    if epoch is None or not indices:
        return _unknown_position()
    if i in points:
        return dict(points[i])
    j = bisect_left(indices, i)
    a = indices[j - 1] if j else None
    b = indices[j] if j < len(indices) else None
    near = min(
        (k for k in (a, b) if k is not None), key=lambda k: abs(times[i] - times[k])
    )
    radius = min(142.0, 1.0 + abs(times[i] - times[near]) * SPEED)
    if a is not None and b is not None:
        left, right = points[a], points[b]
        for endpoint, other in ((left, right), (right, left)):
            if ("native_neighbor_ids" in endpoint
                    and not set(endpoint["native_neighbor_ids"]).intersection(other["observation_ids"])):
                return _unknown_position()
        dt = times[b] - times[a]
        distance = math.dist(left["position"], right["position"])
        if distance <= 2.0 + dt * SPEED:
            alpha = (times[i] - times[a]) / dt
            xy = [
                (1 - alpha) * x + alpha * y
                for x, y in zip(left["position"], right["position"])
            ]
            # Keep shared/ambiguous endpoints from certifying an individual identity.
            status = (
                "assigned"
                if dt <= MAX_SAMPLE_GAP
                and left["identity_status"] == right["identity_status"] == "assigned"
                else "ambiguous"
            )
            reachable = True
            if surface is not None:
                if (a, b) not in bridge_cache:
                    start, end = left["position"], right["position"]
                    # Two jittering detections on the same edge may both be just
                    # outside the artwork. Do not enlarge an interior crossing.
                    edge_limit = 0.75
                    if dt <= MAX_SAMPLE_GAP and distance <= 2.0 + SPEED * dt:
                        edge_limit = max(edge_limit, min(1.5, max(surface.distance_at(start), surface.distance_at(end))))
                    blocked = distance >= 1.5 and any(
                        surface.distance_at(point) > edge_limit
                        for point in np.linspace(
                            start, end, math.ceil(distance * 2) + 1
                        )
                    )
                    path = surface.bridge(start, end, dt, SPEED) if blocked else None
                    bridge_cache[a, b] = (not blocked or path is not None, path)
                reachable, path = bridge_cache[a, b]
                if path is not None:
                    coords, arc = path
                    xy = [
                        float(np.interp(alpha * arc[-1], arc, coords[:, axis]))
                        for axis in (0, 1)
                    ]
            if reachable:
                return dict(
                    position=xy,
                    position_source="interpolated",
                    identity_status=status,
                    observation_ids=[],
                    support_ids=left["observation_ids"] + right["observation_ids"],
                    identity_candidates=sorted(
                        set(left["identity_candidates"] + right["identity_candidates"])
                    ),
                    method="v2_bracket",
                    uncertainty={"radius_percent": radius},
                )
        # An unexplained relocation has unknown timing. Finish the previous
        # segment and mark the new observation as a discontinuity in the writer.
        near = a
    if ("native_neighbor_ids" in points[near]
            or max_prior_ms is not None and abs(times[i] - times[near]) > max_prior_ms):
        return _unknown_position()
    return dict(
        position=points[near]["position"],
        position_source="prior_only",
        identity_status="ambiguous",
        method="v2_last_or_next_location",
        observation_ids=[],
        support_ids=points[near]["observation_ids"],
        uncertainty={
            "radius_percent": min(142.0, 1.0 + abs(times[i] - times[near]) * SPEED)
        },
    )


def visibility_bridges(raw, points, epochs, rows, times, surface, blocked):
    """Only interpolate empty visible islands between two independent named roots."""
    extra = {}
    frames = raw["frames"]
    moves = defaultdict(list)
    for uid, t in movement_boundaries(raw, times, dict(zip(times, range(len(times)))), epochs):
        moves[uid].append(t)
    for uid, measurements in points.items():
        ordered = sorted(measurements)
        for a, b in zip(ordered, ordered[1:]):
            dt = times[b] - times[a]
            if epochs[uid][a] == epochs[uid][b] or dt > ANCHOR_WINDOW or b - a < 3:
                continue
            if any(times[a] < t <= times[b] for t in moves[uid]):
                continue
            left, right = measurements[a], measurements[b]
            if any(
                p["position_source"] != "observed" or p["identity_status"] != "assigned"
                for p in (left, right)
            ):
                continue
            if any(
                i in blocked.get(uid, ())
                or rows[i][uid]["life_state"] == "dead"
                or rows[i][uid].get("life_segment_id")
                != rows[a][uid].get("life_segment_id")
                or nonlive_frame(frames[i])
                or frames[i].get("validity", {}).get("cut")
                or (i > a and times[i] - times[i - 1] > MAX_SAMPLE_GAP)
                for i in range(a, b + 1)
            ):
                continue
            hidden_ms = sum(
                times[i + 1] - times[i] for i in range(a, b) if not valid(frames[i])
            )
            if not 0 < hidden_ms <= MAX_SAMPLE_GAP:
                continue
            cache = {}
            for i in range(a + 1, b):
                epoch = epochs[uid][i]
                if epoch is None:
                    continue
                state = dense_state(
                    i, times, cache, [a, b], measurements, epoch, surface
                )
                if state["position_source"] == "interpolated":
                    state.update(
                        method="short_minimap_dropout", identity_status="ambiguous"
                    )
                    extra[uid, i] = state
    return extra


def recover(
    raw,
    surface=None,
    *,
    bridge_dropouts=False,
    scoring="legacy",
    speed_window=SPEED_EXCLUSION_WINDOW,
    audit=None,
    temporal_votes=False,
    weak_tracks=False,
):
    if (
        scoring not in SCORE_MODES
        or not math.isfinite(speed_window)
        or speed_window < 0
    ):
        raise ValueError("Invalid V2 scoring mode or speed exclusion window")
    diagnostics = dict(scoring=scoring, speed_window_ms=speed_window)
    roster, times, rows, epochs, views, batches, anchors = prepare(
        raw, pure_scores=scoring != "legacy"
    )
    blocked = apply_identity_conflicts(raw, batches, epochs, anchors, MAX_SAMPLE_GAP, SPEED)
    bracketed_groups(batches, epochs, anchors, roster)
    tracks = build_tracks(batches, views, epochs)
    if scoring in ("legacy", "legacy_quality"):
        candidates = score_tracks(
            tracks, roster, epochs, anchors, weighted=scoring == "legacy_quality"
        )
    else:
        candidates = frame_candidates(
            tracks,
            roster,
            epochs,
            anchors,
            additive=scoring.endswith("sum"),
            weighted=scoring.startswith("weighted"),
        )
    chosen = assign(
        tracks, candidates, epochs, speed_window=speed_window, diagnostics=diagnostics
    )
    if temporal_votes:
        if scoring != "weighted_sum":
            raise ValueError("Temporal voting requires weighted_sum")
        from .trajectory_temporal_votes import extend_candidates
        diagnostics["temporal_votes"] = extend_candidates(
            raw, tracks, batches, epochs, candidates, chosen,
            speed=SPEED, speed_window=speed_window, assign=assign,
        )
    if audit is not None:
        audit.assignment(tracks, roster, epochs, candidates, chosen)
    points = measured_points(tracks, candidates, chosen)
    if weak_tracks:
        from .trajectory_weak_tracks import reject_weak_tracks
        rejected = reject_weak_tracks(
            raw, tracks, chosen, points, times, rows, epochs, blocked, surface
        )
        diagnostics["rejected_weak_tracks"] = rejected
        if audit is not None:
            audit.emit("weak_tracks", rejected=rejected)
    extend_allied_tracks(raw, batches, epochs, points, SPEED, speed_window)
    indexed = defaultdict(list)
    for uid in roster:
        for i in sorted(points[uid]):
            indexed[uid, epochs[uid][i]].append(i)
    cross_view = (
        visibility_bridges(raw, points, epochs, rows, times, surface, blocked)
        if bridge_dropouts
        else {}
    )
    scope = minimap_players(raw)
    movement_at = {
        (event["player_uid"], event["video_ms"]): event
        for event in raw.get("visual_relocations", ())
    }
    life_returns = {
        key: event["evidence_id"] for key, event in movement_at.items()
        if event.get("kind") == "life_return"
    }
    possible_arrivals = {(e["player_uid"], e["video_ms"]) for e in raw.get("possible_visual_relocations", ())}
    frames = []
    bridges = defaultdict(dict)
    for i, f in enumerate(raw["frames"]):
        players = []
        for uid in roster:
            epoch = epochs[uid][i]
            key = uid, epoch
            state = cross_view.get((uid, i)) or dense_state(
                i, times, bridges[key], indexed[key], points[uid], epoch, surface,
                max_prior_ms=MAX_SAMPLE_GAP if scope is not None else None,
            )
            if i in blocked.get(uid, ()):
                state["identity_conflict"] = True
            p = rows[i][uid]
            state.update(
                player_uid=uid,
                life_state=p["life_state"],
                life_segment_id=p.get("life_segment_id"),
            )
            if i and epoch is not None:
                previous = frames[-1]["players"][len(players)]["position"]
                state["break_before"] = (
                    epoch != epochs[uid][i - 1]
                    or previous is None
                    or (
                        state["position"] is not None
                        and math.dist(previous, state["position"])
                        > 1.0 + SPEED * (times[i] - times[i - 1])
                    )
                )
            for field_name in (
                "life_source", "life_observed_at_ms", "killfeed_video_ms", "life_before_feed"
            ):
                if field_name in p:
                    state[field_name] = p[field_name]
            if p["life_state"] == "unknown" and state["position"] is not None:
                state["conditional_alive"] = True
            if scope is not None and uid not in scope:
                if (uid, times[i]) in life_returns:
                    state["verified_life_return"] = life_returns[uid, times[i]]
                players.append(state)
                continue
            if (uid, times[i]) in movement_at:
                event = movement_at[uid, times[i]]
                state["verified_displacement"] = {
                    k: event[k]
                    for k in ("evidence_id", "ability", "portal", "kind")
                    if k in event
                }
            elif (uid, times[i]) in possible_arrivals:
                state["boundary_reason"] = "native_teleport_timing_unconfirmed"
                state["break_before"] = True
            players.append(state)
        frames.append(
            {
                **{
                    k: f[k]
                    for k in (
                        "round_uid",
                        "frame_id",
                        "video_ms",
                        "view_valid",
                        "validity",
                    )
                    if k in f
                },
                "players": players,
            }
        )
    return {
        **{
            k: raw[k]
            for k in ("asset_id", "map_uid", "mode", "coordinate_space", "roster", "minimap_team_uid")
            if k in raw
        },
        "schema_version": "trajectory-routes-v2",
        "frames": frames,
        "provenance": {
            "engine": "v2_offline_assignment",
            "upstream": raw.get("provenance", {}),
        },
        "solver": {
            **diagnostics,
            "tracklets": len(tracks),
            "assigned_tracklets": len(chosen),
            "observation_batches": len(batches),
            "map_surface": surface is not None,
        },
    }


def add_assignment_options(parser):
    parser.add_argument("--scoring", choices=SCORE_MODES, default="weighted_sum")
    parser.add_argument(
        "--speed-window",
        type=float,
        default=2000,
        help="Exclusive ownership speed horizon in milliseconds",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--viewer", type=Path, help="Also write a replay HTML using --config"
    )
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path, help="New routes JSON file")
    parser.add_argument(
        "--config", type=Path, help="Round source configuration for registered artwork"
    )
    add_assignment_options(parser)
    args = parser.parse_args()
    if args.viewer and (
        not args.config
        or args.viewer.exists()
        or args.viewer.resolve() == args.output.resolve()
    ):
        parser.error("--viewer needs --config and a distinct new HTML path")
    raw = json.loads(args.raw.read_bytes())
    surface = None
    if args.config:
        from .trajectory_route_surface import load

        source = json.loads(args.config.read_bytes())["sources"][raw["map_uid"]]
        if "avatar_diameter_px" in source:
            raw.setdefault("avatar_diameter_px", source["avatar_diameter_px"])
        surface = load(source, raw["frames"])
    routes = recover(raw, surface, scoring=args.scoring, speed_window=args.speed_window)
    withhold_unsupported_priors(routes)
    withhold_expired_observer_priors(routes, raw)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=args.output.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        with tmp.open("w", encoding="utf-8") as out:
            json.dump(routes, out, separators=(",", ":"), allow_nan=False)
        if os.name == "nt":
            tmp.rename(args.output)
        else:
            os.link(tmp, args.output)
    finally:
        tmp.unlink(missing_ok=True)
    if args.viewer:
        from .trajectory_route_export import write_viewer

        args.viewer.parent.mkdir(parents=True, exist_ok=True)
        write_viewer(args.viewer, raw, routes, source)


if __name__ == "__main__":
    main()
