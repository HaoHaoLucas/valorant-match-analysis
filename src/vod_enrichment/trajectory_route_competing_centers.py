"""Resolve competing centers for a named portrait before seeding optical flow."""

from collections import Counter, defaultdict
import math

from .agent_identity_data import model_agent_label
from . import trajectory_route_appearance as visual
from .trajectory_route_camera_portraits import CameraPortraits
from .trajectory_route_portrait_sequences import _epochs


def _strong(detection):
    return detection.get("detector_score", 0) >= 0.75


def _witness(rows, candidate, previous, diameter):
    nearby = [
        r
        for r in rows
        if _strong(r)
        and math.dist(r["center_px"], candidate["center_px"]) <= 0.45 * diameter
    ]
    if len(nearby) != 1:
        return None
    row = nearby[0]
    if math.dist(row["center_px"], candidate["center_px"]) + 0.2 * diameter > math.dist(
        row["center_px"], previous["center_px"]
    ):
        return None
    return row


def _proposals(bundle, diameter, observations):
    frames = {f["video_ms"]: f for f in bundle["frames"] if visual.valid(f)}
    roster = {p["player_uid"]: p for p in bundle["roster"]}
    samples = defaultdict(dict)
    for obs in observations:
        t = obs["video_ms"]
        if (
            t in frames
            and obs.get("view_valid")
            and obs["round_uid"] == frames[t]["round_uid"]
        ):
            for row in obs.get("detections", []):
                if not row.get("center_px") or not row.get("detection_id"):
                    continue
                samples[t][row["detection_id"]] = row
    times = sorted(samples)
    if len(times) < 3:
        return
    epochs = _epochs(bundle["frames"], set(roster))
    for left, t, right in zip(times, times[1:], times[2:]):
        if max(t - left, right - t) > 300:
            continue
        owners = Counter(
            i for p in frames[t]["players"] for i in p.get("observation_ids", [])
        )
        for state in frames[t]["players"]:
            if (
                not visual.named_root(state)
                or len(state["observation_ids"]) != 1
                or state.get("provenance", {}).get("human_confirmed")
            ):
                continue
            uid = state["player_uid"]
            if len({epochs.get((s, uid)) for s in (left, t, right)}) != 1:
                continue
            key = state["observation_ids"][0]
            old = samples[t].get(key)
            if not old or owners[key] != 1:
                continue
            alternatives = [
                row
                for k, row in samples[t].items()
                if not owners[k]
                and _strong(row)
                and row["detector_score"] >= old.get("detector_score", 0) + 0.15
                and math.dist(row["center_px"], old["center_px"]) <= 0.85 * diameter
                and row.get("center_plot")
                and all(0 <= x <= 100 for x in row["center_plot"])
            ]
            if len(alternatives) != 1:
                continue
            candidate = alternatives[0]
            witnesses = []
            for side in (left, right):
                row = _witness(samples[side].values(), candidate, old, diameter)
                if row is None or any(
                    p["player_uid"] != uid
                    and row["detection_id"] in p.get("observation_ids", [])
                    for p in frames[side]["players"]
                ):
                    break
                witnesses.append((side, row))
            if len(witnesses) == 2:
                yield (
                    t,
                    uid,
                    model_agent_label(roster[uid].get("agent")),
                    [(t, old), (t, candidate), *witnesses],
                )


def resolve(bundle, source, manifest, *, observations=None):
    """Keep the original binding unless four native crops agree on agent and team color."""
    diameter = source["avatar_diameter_px"]
    if observations is None:
        observations = bundle.get("observations", [])
    proposals = list(_proposals(bundle, diameter, observations))
    if not proposals:
        return bundle, []
    needed = defaultdict(dict)
    for _, _, _, readings in proposals:
        for t, row in readings:
            needed[t][row["detection_id"]] = dict(
                center=row["center_px"], id=row["detection_id"]
            )
    model = CameraPortraits(manifest)
    classified = {}
    for t, roi in visual._crops_at(
        source["media_path"], source["registration"]["rect"], needed
    ):
        for row in model.classify(roi, diameter, list(needed[t].values())):
            classified[t, row["id"]] = row

    claims = Counter(group[1][1]["detection_id"] for _, _, _, group in proposals)
    changes = {}
    for t, uid, agent, readings in proposals:
        rows = [classified[s, d["detection_id"]] for s, d in readings]
        old, candidate = (d for _, d in readings[:2])
        if (
            not agent
            or claims[candidate["detection_id"]] != 1
            or any(
                r.get("agent") != agent
                or r.get("score", 0) < 0.98
                or r.get("color_score", 0) < 0.9
                for r in rows
            )
            or len({r["color"] for r in rows}) != 1
        ):
            continue
        changes[t, uid] = dict(
            video_ms=t,
            player_uid=uid,
            previous_id=old["detection_id"],
            detection_id=candidate["detection_id"],
            position=candidate["center_plot"],
            witness_ids=[d["detection_id"] for _, d in readings[2:]],
        )
    if not changes:
        return bundle, []
    corrected = []
    for f in bundle["frames"]:
        players = []
        for p in f["players"]:
            change = changes.get((f["video_ms"], p["player_uid"]))
            if change:
                p = dict(
                    p,
                    position=change["position"],
                    observation_ids=[change["detection_id"]],
                )
            players.append(p)
        corrected.append(dict(f, players=players))
    return dict(bundle, frames=corrected), list(changes.values())
