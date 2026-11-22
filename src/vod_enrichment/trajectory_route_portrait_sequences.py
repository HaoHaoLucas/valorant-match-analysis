"""Recover isolated portrait tracks when individual frames do not seed a gallery."""

from collections import Counter, defaultdict
import math
from statistics import median

from .agent_names import agent_key
from . import trajectory_route_appearance as visual
from .trajectory_route_camera_portraits import CameraPortraits
from .trajectory_route_roster import _team_colors
from .trajectory_routes import SPEED


def _epochs(frames, missing):
    epochs = defaultdict(int)
    previous = {}
    result = {}
    for frame in frames:
        valid = visual.valid(frame)
        t = frame["video_ms"]
        for state in frame["players"]:
            uid = state["player_uid"]
            if uid not in missing:
                continue
            life = state.get("life_segment_id")
            last_time, last_life = previous.get(uid, (t, life))
            if (
                not valid
                or state["life_state"] == "dead"
                or state.get("break_before")
                or state.get("verified_displacement")
                or t - last_time > 300
                or life != last_life
            ):
                epochs[uid] += 1
            previous[uid] = t, life
            if valid and state["life_state"] != "dead":
                result[t, uid] = epochs[uid]
    return result


def _sequences(options, epochs, diameter, cadence):
    """A repeating class at one static texture cannot seed an entire route."""
    accepted = []

    def keep(track):
        if len(track) < 3 or track[-1]["video_ms"] - track[0]["video_ms"] < 350:
            return
        start = track[0]["center"]
        if not any(math.dist(start, row["center"]) >= 0.35 * diameter for row in track):
            return
        for j, row in enumerate(track):
            k = min(max(0, j - 1), len(track) - 3)
            support = [other["detection_id"] for other in track[k : k + 3]]
            accepted.append(
                dict(row, sequence_support=support, detector_cadence_ms=cadence)
            )

    limit = min(500, max(260, 2.1 * cadence))
    for uid, rows in options.items():
        track = []
        for row in rows:
            t = row["video_ms"]
            if track:
                prev = track[-1]
                dt = t - prev["video_ms"]
                if (
                    epochs[t, uid] != epochs[prev["video_ms"], uid]
                    or not 0 < dt <= limit
                    or math.dist(prev["position"], row["position"]) > 1 + SPEED * dt
                ):
                    keep(track)
                    track = []
            track.append(row)
        keep(track)
    return accepted


def _classifications(source, samples, manifest):
    model = CameraPortraits(manifest)
    for t, roi in visual._crops_at(
        source["media_path"], source["registration"]["rect"], samples
    ):
        yield (
            t,
            model.classify(
                roi,
                source["avatar_diameter_px"],
                [
                    dict(center=d["center_px"], id=d["id"], position=d["position"])
                    for d in samples[t]
                ],
            ),
        )


def search(bundle, source, centers, evidence, manifest, classifications=None):
    roster = {p["player_uid"]: p for p in bundle["roster"]}
    missing = set(roster) - {e["uid"] for e in evidence["exemplars"]}
    samples = {row["video_ms"]: row["detections"] for row in centers["frames"]}
    if not missing or len(samples) < 3:
        return []
    native = {f["video_ms"]: f for f in bundle["frames"] if f["video_ms"] in samples}
    epochs = _epochs(bundle["frames"], missing)
    diameter = source["avatar_diameter_px"]
    votes = defaultdict(Counter)
    candidates = defaultdict(list)
    if classifications is None:
        readings = _classifications(source, samples, manifest)
    else:
        # Shared only by the two passes of this one export; the second pass
        # recomputes ownership and palette with its own set of named witnesses.
        if not classifications:
            classifications.update(_classifications(source, samples, manifest))
        readings = classifications.items()
    for t, rows in readings:
        states = native[t]["players"]
        owners = {
            key: p["player_uid"]
            for p in states
            if visual.named_root(p)
            for key in p["observation_ids"]
        }
        confident = [
            r for r in rows if r.get("score", 0) >= 0.99 and r["color_score"] >= 0.98
        ]
        frequencies = Counter((agent_key(r["agent"]), r["color"]) for r in confident)
        for row in confident:
            if frequencies[agent_key(row["agent"]), row["color"]] != 1 or any(
                math.dist(other["center"], row["center"]) < diameter
                for other in rows
                if other is not row
            ):
                continue
            uid = owners.get(row["id"])
            if uid is not None:
                if agent_key(roster[uid]["agent"]) == agent_key(row["agent"]) and uid not in missing:
                    votes[uid][row["color"]] += 1
                continue
            candidates[agent_key(row["agent"])].append(
                dict(
                    video_ms=t,
                    detection_id=row["id"],
                    kind="temporal_portrait",
                    center=row["center"],
                    position=row["position"],
                    color=row["color"],
                    agent_score=row["score"],
                    color_score=row["color_score"],
                    readability=row["readable"],
                )
            )
    # Derive the round palette from named peers. The missing players never vote
    # for their own color and mirroring an agent across teams is supported.
    palette = _team_colors(votes, bundle["roster"])
    if not palette:
        return []
    options = defaultdict(list)
    for uid in sorted(missing):
        p = roster[uid]
        for row in candidates[agent_key(p["agent"])]:
            if (
                palette.get(row["color"]) == p["team_uid"]
                and (row["video_ms"], uid) in epochs
                and sum(
                    q["team_uid"] == p["team_uid"] and agent_key(q["agent"]) == agent_key(p["agent"])
                    for q in roster.values()
                )
                == 1
            ):
                options[uid].append(
                    dict(
                        row,
                        player_uid=uid,
                        agent=p["agent"],
                        team_uid=p["team_uid"],
                        palette_witnesses=sorted(
                            v
                            for v in votes
                            if votes[v][row["color"]]
                            and roster[v]["team_uid"] == p["team_uid"]
                        ),
                    )
                )
    ts = sorted(samples)
    return _sequences(
        options, epochs, diameter, median(b - a for a, b in zip(ts, ts[1:]))
    )
