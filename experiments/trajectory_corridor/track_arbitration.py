"""Arbitrate independent position estimates against an immutable earlier review.

Whole-path hypotheses use recovery_review.extend_review. This interface is for
estimates that already have an owner and can be evaluated at individual native
times. It cannot transfer a detection, identity or life state.
"""

from collections import Counter, defaultdict
from itertools import pairwise
from math import dist

from src.vod_enrichment.alignment import valid_minimap_frame
from src.vod_enrichment.trajectory_alternative_guards import protected_player
from src.vod_enrichment.trajectory_clock import FrameIndex, _finite
from src.vod_enrichment.trajectory_team_paths import valid_point
from src.vod_enrichment.trajectory_v2 import MAX_SAMPLE_GAP, SPEED

from .recovery_guards import portrait_evidence, relocated_players, replay_overlap


def _xy(value):
    if not valid_point(value) or any(isinstance(v, bool) for v in value):
        raise ValueError("Expected a finite plot position")
    return tuple(value)


def _reservations(previous):
    locked = {}
    for row in previous.get("invalidated_positions", ()):
        locked[row["player_uid"], row["video_ms"]] = None
    for w in previous["accepted"]:
        for p in w["points"]:
            key = w["player_uid"], p["video_ms"]
            xy = _xy(p["position"])
            if locked.setdefault(key, xy) != xy:
                raise ValueError("Inconsistent previous review")
    return locked


def _direct(p):
    return p.get("position_source") in ("observed", "tracked")


def _direct_support(evidence, f, original, player):
    """A shared group may cite a center. Two direct owners cannot claim it."""
    uid = player["player_uid"]
    ids = player.get("observation_ids")
    if not ids or not all(
        evidence.allows(f["video_ms"], oid, uid, allow_missing=True) for oid in ids
    ):
        return False
    return not any(
        other["player_uid"] != uid
        and _direct(other)
        and any(oid in ids for oid in other.get("observation_ids", ()))
        for frame in (f, original)
        for other in frame["players"]
    )


def _timeline(raw, route, times, uid, locked, observations, evidence=None):
    """Build the fallback path including earlier changes and actual discontinuities."""
    base, epochs, protected, anchors = [], [], set(), set()
    last = None
    for i, (f, r) in enumerate(zip(route["frames"], raw["frames"], strict=True)):
        t = times[i]
        if t != r["video_ms"] or f["round_uid"] != r["round_uid"]:
            raise ValueError("Unmatched original frame")
        (p,) = (x for x in f["players"] if x["player_uid"] == uid)
        (original,) = (x for x in r["players"] if x["player_uid"] == uid)
        tick = observations.get(t)
        usable = (
            valid_minimap_frame(f)
            and valid_minimap_frame(r)
            and (tick is None or valid_minimap_frame(tick))
            and all(x["life_state"] in ("alive", "unknown") for x in (p, original))
            and p.get("life_segment_id") == original.get("life_segment_id")
            and not replay_overlap(raw, t, t)
        )
        if not usable:
            base.append(None)
            epochs.append(None)
            last = None
            continue
        pos = p.get("position")
        xy = None if pos is None else _xy(pos)
        base.append(locked.get((uid, t), xy))
        disputed = any(
            x.get("identity_conflict") or x.get("rejected_observation_ids")
            for x in (p, original)
        )
        if (
            evidence is not None
            and _direct(p)
            and xy is not None
            and base[-1] == xy
            and not disputed
            and _direct_support(evidence, f, r, p)
        ):
            anchors.add(i)
        if (
            disputed
            or any(
                _direct(x) or x.get("observation_ids") or protected_player(x)
                for x in (p, original)
            )
            or any(
                d.get("named_pov_evidence", {}).get("player_uid") == uid
                for d in (tick or {}).get("detections", ())
            )
        ):
            protected.add(i)
        # A missing point often carries break_before. If a previous review
        # filled it, the new edge still has to be checked in both directions.
        boundary = (
            last is None
            or t - times[i - 1] > MAX_SAMPLE_GAP
            or route["frames"][i - 1]["round_uid"] != f["round_uid"]
            or last.get("life_segment_id") != p.get("life_segment_id")
            or any(
                x.get("boundary_reason")
                or x.get("verified_life_return")
                or x.get("verified_displacement")
                for x in (p, original)
            )
            or (
                p.get("break_before")
                and last.get("position") is not None
                and pos is not None
            )
            or replay_overlap(raw, times[i - 1], t)
            or uid in relocated_players(raw, times[i - 1], t)
        )
        epochs.append(i if boundary else epochs[-1])
        last = p
    return base, epochs, protected, anchors


def _best_path(times, base, epochs, proposed, *, required_links=None):
    """Keep the largest feasible subset, preferring earlier points on exact ties.

    Each state ends at the most recent non-missing position. Missing samples
    carry that state until the normal V2 motion horizon or a real boundary.
    Retaining only the best prefix for each endpoint is sufficient because
    future feasibility depends only on the last observed time and position.
    When reconsidering priors on an already connected span, keep both ends
    connected and allow only the original exceptions in required_links.
    """

    def rank(path):
        return -len(path), path

    states = {None: ()}
    for i, fallback in enumerate(base):
        if epochs[i] in (None, i):
            states = {None: min(states.values(), key=rank)}
        choices = [(fallback, False)]
        if i in proposed:
            choices.append((proposed[i], True))
        current = {}
        for end, kept in states.items():
            if end is not None and times[i] - times[end[0]] > MAX_SAMPLE_GAP:
                if required_links is not None:
                    continue
                end = None
            for xy, take in choices:
                if xy is not None and end is not None:
                    j, before = end
                    limit = 2.0 + SPEED * (times[i] - times[j])
                    if required_links is not None:
                        limit = max(limit, required_links.get((j, i), 0))
                    elif fallback is not None and base[j] is not None:
                        limit = max(limit, dist(base[j], fallback))
                    if dist(before, xy) > limit + 1e-8:
                        continue
                key = end if xy is None else (i, xy)
                path = kept + (i,) if take else kept
                if key not in current or rank(path) < rank(current[key]):
                    current[key] = path
        if not current:
            return None
        states = current
    return set(min(states.values(), key=rank))


def _spans(times, points, epochs, *, optional=None):
    """Join consecutive positions across short holes, never across real cuts."""
    span = []
    for i, xy in enumerate(points):
        if xy is None or epochs[i] is None:
            continue
        if span and (
            epochs[span[-1]] != epochs[i] or times[i] - times[span[-1]] > MAX_SAMPLE_GAP
        ):
            yield span
            span = []
        span.append(i)
        if optional is not None and i not in optional and len(span) > 1:
            # A fixed endpoint separates independent problems. An impossible
            # edge on its left must not block a feasible repair on its right.
            yield span
            span = [i]
    if len(span) > 1:
        yield span


def _jumps(times, path, span):
    for a, b in pairwise(span):
        step = dist(path[a], path[b])
        if step > 2.0 + SPEED * (times[b] - times[a]) + 1e-8:
            yield (a, b), step


def reconcile_priors(raw, route, review):
    """Keep reviewed evidence fixed when it conflicts with a held position.

    Only an unprotected prior can be withdrawn. Retain the longest possible
    subsequence and require a checkable join across every new hole. If this
    is impossible, retain the original values and report the unresolved edge.
    """
    times = FrameIndex(route["frames"]).times
    ticks = {o["video_ms"]: o for o in raw["observations"]}
    locked = _reservations(review)
    removed, joins = [], []
    for uid in sorted({u for u, _ in locked}):
        path, epochs, protected, _ = _timeline(raw, route, times, uid, locked, ticks)
        players = [
            next(p for p in f["players"] if p["player_uid"] == uid)
            for f in route["frames"]
        ]
        original = [p.get("position") for p in players]
        exceptions = dict(
            edge
            for span in _spans(times, original, epochs)
            for edge in _jumps(times, original, span)
        )
        flexible = {
            i
            for i, player in enumerate(players)
            if i not in protected
            and (uid, times[i]) not in locked
            and player.get("position_source") == "prior_only"
            and player.get("identity_status") != "assigned"
        }
        # The two outer positions are always retained, even for a run of priors.
        for span in _spans(times, path, epochs, optional=flexible):
            issues = [
                edge
                for edge, step in _jumps(times, path, span)
                if step > exceptions.get(edge, 0) + 1e-8
            ]
            if not issues:
                continue
            indices = {i: j for j, i in enumerate(span)}
            optional = {indices[i]: path[i] for i in span[1:-1]}
            kept = _best_path(
                [times[i] for i in span],
                [None if j in optional else path[i] for j, i in enumerate(span)],
                [0] * len(span),
                optional,
                required_links={
                    (indices[a], indices[b]): d
                    for (a, b), d in exceptions.items()
                    if a in indices and b in indices
                },
            )
            joins.extend(
                dict(
                    player_uid=uid,
                    left_ms=times[a],
                    right_ms=times[b],
                    disposition="unresolved" if kept is None else "withheld_prior",
                )
                for a, b in issues
            )
            if kept is None:
                continue
            removed.extend(
                dict(
                    player_uid=uid, video_ms=times[span[j]], reason="incompatible_prior"
                )
                for j in optional
                if j not in kept
            )
    return dict(
        review,
        invalidated_positions=[*review.get("invalidated_positions", ()), *removed],
        review_joins=joins,
    )


def _decide(raw, route, uid, entries, by_time, locked, observations, evidence):
    times = tuple(by_time)
    base, epochs, protected, anchors = _timeline(
        raw, route, times, uid, locked, observations, evidence
    )
    claims = defaultdict(list)
    decisions = {}
    for source, track in entries:
        last = -1
        for p in track["points"]:
            if (
                not isinstance(p, dict)
                or not {"video_ms", "position"}
                <= p.keys()
                <= {"video_ms", "position", "anchor_ms"}
                or not isinstance(p.get("anchor_ms", ()), (list, tuple))
            ):
                raise ValueError("Position estimates cannot modify other fields")
            t = _finite(p["video_ms"])
            xy = _xy(p["position"])
            i = by_time.get(t)
            if i is None or i <= last:
                raise ValueError("Expected distinct, increasing native timestamps")
            last = i
            refs = [by_time.get(_finite(a)) for a in p.get("anchor_ms", ())]
            if (uid, t) in locked:
                reason = "reserved"
            elif epochs[i] is None:
                reason = "unavailable"
            elif i in protected:
                reason = "protected"
            elif any(j not in anchors or epochs[j] != epochs[i] for j in refs):
                reason = "unavailable_anchor"
            else:
                claims[i].append((xy, track["rule"], source))
                continue
            decisions[source, i] = reason

    choices = {
        i: rows[0][0] for i, rows in claims.items() if len({r[0] for r in rows}) == 1
    }
    kept = _best_path(times, base, epochs, choices)
    for i, rows in claims.items():
        # A second vote for the same location cannot break a tie or change
        # the optimization objective. Keep one source for an agreed point.
        winner = min(rows)[2]
        for _, _, source in rows:
            if i not in choices:
                reason = "disagreement"
            elif source != winner:
                reason = "duplicate"
            elif i not in kept:
                reason = "motion"
            else:
                reason = "accepted"
            decisions[source, i] = reason
    return decisions, epochs


def extend_tracks(raw, route, previous, tracks):
    """Append position-only tracks, keeping a disposition for each input point.

    Each input has rule, player_uid and increasing points. Each point has
    video_ms, position and optional anchor_ms, the native times of this
    player's supporting direct observations. A cut, missing anchor or earlier
    replacement of the anchor invalidates the dependent estimate.
    """
    if not tracks:
        return previous
    by_time = {t: i for i, t in enumerate(FrameIndex(route["frames"]).times)}
    observations = {o["video_ms"]: o for o in raw["observations"]}
    evidence = portrait_evidence(raw)
    locked = _reservations(previous)
    players = defaultdict(list)
    for source, track in enumerate(tracks):
        if (
            not isinstance(track, dict)
            or set(track) != {"player_uid", "rule", "points"}
            or not isinstance(track["points"], (list, tuple))
            or not track["points"]
            or not all(
                isinstance(track[k], str) and track[k] for k in ("rule", "player_uid")
            )
        ):
            raise ValueError("Expected an independent, nonempty position track")
        players[track["player_uid"]].append((source, track))

    accepted, conflicts = list(previous["accepted"]), list(previous["conflicts"])
    counts = Counter()
    for uid, entries in players.items():
        decisions, epochs = _decide(
            raw, route, uid, entries, by_time, locked, observations, evidence
        )
        counts.update(decisions.values())
        for source, track in entries:
            last, status = -1, None
            for p in track["points"]:
                i = by_time[p["video_ms"]]
                reason = decisions[source, i]
                if status != reason or i != last + 1 or epochs[i] != epochs[last]:
                    part = dict(
                        rule=track["rule"],
                        player_uid=uid,
                        points=[],
                        source_track=source,
                    )
                    if reason == "accepted":
                        accepted.append(part)
                    else:
                        part["conflict_reason"] = reason
                        conflicts.append(part)
                part["points"].append(p)
                last, status = i, reason
    return dict(
        previous, accepted=accepted, conflicts=conflicts, pointwise=dict(counts)
    )
