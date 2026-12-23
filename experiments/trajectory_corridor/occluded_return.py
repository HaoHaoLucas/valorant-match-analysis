"""Estimate a stationary, covered teammate on the native clock.

A confirmed shared portrait supports a forward continuation. Independent
portrait votes can also support a backward continuation until the start of
that shot. Never claim the guide's observations as the hidden player's.
"""

from itertools import groupby, pairwise
from math import dist

from src.vod_enrichment.alignment import nonlive_frame, valid_minimap_frame
from src.vod_enrichment.trajectory_alternative_guards import protected_player
from src.vod_enrichment.trajectory_team_paths import valid_point

from .mirrored_brackets import _continuous
from .recovery_guards import portrait_evidence, relocated_players
from .weak_observation import _candidates, _grid, _strong, _tracks


def _shared(rows, times, uid, start, evidence):
    """Find an explicit two-person group immediately before a missing run."""
    hits = []
    for i in range(start - 1, -1, -1):
        if times[start] - times[i] > 700:
            break
        p = rows[i][uid]
        if p.get("position_source") == "prior_only" and not hits:
            continue
        people = set(p.get("identity_candidates", ()))
        if (
            p.get("method") != "v2_visible_team_group"
            or len(people) != 2
            or uid not in people
        ):
            break
        guide = (people - {uid}).pop()
        if guide not in rows[i] or (hits and hits[0][1] != guide):
            return
        for key in p.get("observation_ids", ()):
            if key not in rows[i][guide].get("observation_ids", ()):
                return
            if not all(evidence.allows(times[i], key, u) for u in people):
                return
            hits.append((i, guide))
    if (
        len(hits) >= 3
        and times[start] - times[hits[0][0]] <= 250
        and times[hits[0][0]] - times[hits[-1][0]] >= 250
    ):
        yield hits[-1][0], start, hits[0][1]


def _return(votes, times, rows, peers):
    """Stop before the first returning detection, preserving the weak track."""
    for track in _tracks(votes, times):
        if not _strong(track, times) or sum(s >= 0.12 for _, _, s in track) < 3:
            continue
        near = [
            u
            for u in peers
            if all(
                valid_point(rows[i][u].get("position"))
                and dist(xy, rows[i][u]["position"]) < 2.75
                for i, xy, _ in track
            )
        ]
        if len(near) == 1:
            yield track[-1][0], track[0][0], near[0]
        break


def _supported(raw, fs, rows, times, uid, guide, peers, evidence, votes, a, b):
    if guide not in peers or not _continuous(fs, rows, (uid, guide), a, b):
        return False
    if {uid, guide} & relocated_players(raw, times[a], times[b]):
        return False
    reference = rows[a][guide].get("position")
    if not valid_point(reference):
        return False
    observed = []
    for i in range(a, b + 1):
        original = raw["frames"][i]
        native = {p["player_uid"]: p for p in original["players"]}
        if (
            valid_minimap_frame(fs[i]) != valid_minimap_frame(original)
            or nonlive_frame(original)
            or original.get("cut")
            or original.get("validity", {}).get("cut")
            or any(
                v not in native
                or native[v].get("life_state") not in ("alive", "unknown")
                or protected_player(rows[i][v])
                or protected_player(native[v])
                for v in (uid, guide)
            )
        ):
            return False
        if not valid_minimap_frame(fs[i]):
            # A single failed layout check can split a stationary run.
            before, after = (rows[j][guide].get("position") for j in (i - 1, i + 1))
            if (
                not valid_point(before)
                or not valid_point(after)
                or dist(before, after) > 0.75
            ):
                return False
            continue
        p = rows[i][guide]
        if not valid_point(p.get("position")) or dist(reference, p["position"]) > 1.2:
            return False
        if any(
            rows[i][u].get("life_state") != "dead"
            and (
                not valid_point(rows[i][u].get("position"))
                or dist(reference, rows[i][u]["position"]) < 4
            )
            for u in peers
            if u != guide
        ):
            return False
        if i in votes and (votes[i] is None or dist(reference, votes[i][0]) > 3):
            return False
        for key in p.get("observation_ids", ()):
            if not evidence.allows(times[i], key, guide):
                return False
            det = evidence.detection(times[i], key)
            if (
                det.get("visual_team_uid") == evidence.teams[guide]
                and det.get("detector_score", 0) >= 0.4
                and det.get("visual_identity_scores", {}).get(guide, 0) >= 0.2
                and valid_point(det.get("center_plot"))
                and dist(det["center_plot"], reference) < 1.5
            ):
                observed.append(times[i])
                break
    return (
        len(observed) >= 5
        and len(observed) >= 0.15 * (b - a + 1)
        and all(y - x <= 1800 for x, y in pairwise([times[a], *observed, times[b]]))
    )


def proposals(raw, route, source):
    if raw.get("minimap_team_uid") is not None or source.get(
        "map_name", ""
    ).casefold() in ("", "bind"):
        return []
    roster, rows, times, observations, ts = _grid(raw, route, source)
    evidence = portrait_evidence(raw)
    fs = route["frames"]
    ticks = dict(zip(ts, observations))
    result = []
    for uid, player in roster.items():
        team = player.get("team_uid")
        peers = {u for u, p in roster.items() if u != uid and p.get("team_uid") == team}
        if not team or len(peers) < 2:
            continue

        def missing(i):
            f = fs[i]
            return (
                rows[i][uid].get("position") is None
                and rows[i][uid]["life_state"] in ("unknown", "alive")
                and not nonlive_frame(f)
                and not f.get("cut")
                and not f.get("validity", {}).get("cut")
            )

        for absent, group in groupby(range(len(fs)), missing):
            if not absent:
                continue
            indices = list(group)
            live = [i for i in indices if valid_minimap_frame(fs[i])]
            if not live or times[live[-1]] - times[live[0]] < 1000:
                continue
            a, b = live[0], live[-1]
            votes = {}
            for i in live:
                tick = ticks.get(times[i])
                if tick:
                    ds = _candidates(tick, uid, team, rows[i], evidence)
                    if ds:
                        votes[i] = ds[0] if len(ds) == 1 else None
            options = []
            if any(_strong(track, times) for track in _tracks(votes, times)):
                for right, stop, guide in _return(votes, times, rows, peers):
                    options.append((a, right, a, stop - 1, guide))
            else:
                for left, _, guide in _shared(rows, times, uid, a, evidence):
                    options.append((left, b, a, b, guide))
            for left, right, start, end, guide in options:
                if not 1000 <= times[end] - times[start] <= 8000 or not _supported(
                    raw,
                    fs,
                    rows,
                    times,
                    uid,
                    guide,
                    peers,
                    evidence,
                    votes,
                    left,
                    right,
                ):
                    continue
                for valid, span in groupby(
                    range(start, end + 1), lambda j: valid_minimap_frame(fs[j])
                ):
                    if valid:
                        points = [
                            dict(
                                video_ms=times[i],
                                position=list(rows[i][guide]["position"]),
                            )
                            for i in span
                        ]
                        result.append(
                            dict(
                                player_uid=uid,
                                guide=guide,
                                reason="stationary_overlap",
                                start_ms=points[0]["video_ms"],
                                end_ms=points[-1]["video_ms"],
                                points=points,
                            )
                        )
                break
    return result
