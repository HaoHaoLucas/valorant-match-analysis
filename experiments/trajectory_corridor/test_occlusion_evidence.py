"""Offline hypotheses must never promote missing observations into facts."""

from copy import deepcopy
from math import dist

import pytest

from .occlusion_evidence import proposals


def fixture(kind):
    roster = [
        dict(player_uid=u, team_uid="A", agent="sage")
        for u in ("target", "peer", "ally")
    ]
    frames = []
    ticks = []
    for i in range(71):
        cells = []
        for uid, x in zip(("target", "peer", "ally"), (20, 21, 70)):
            if kind == "moving_overlap":
                x = 20 + i / 7 + {"target": 0, "peer": 1, "ally": 4}[uid]
            cells.append(
                dict(
                    player_uid=uid,
                    position=[x, 30],
                    life_state="alive",
                    identity_status="assigned",
                    method="v2_track_assignment",
                    observation_ids=[str(i)],
                    identity_support_ids=list(range(5)),
                )
            )
        p = cells[0]
        det = dict(
            visual_team_uid="A",
            visual_identity_scores={"target": 0.9},
            detector_score=0.9,
            center_plot=p["position"],
        )
        ds = [det]
        if kind == "stationary_overlap" and i < 40:
            p.update(
                method="unsupported_identity_prior", position=None, observation_ids=[]
            )
        if kind == "moving_overlap" and 0 < i < 70:
            if i < 50:
                p.update(
                    method="v2_last_or_next_location",
                    position=[20, 30],
                    observation_ids=[],
                )
            else:
                p.update(
                    method="expired_observer_prior", position=None, observation_ids=[]
                )
        if kind == "crowded_hud_return" and 15 < i < 40:
            p.update(method="v2_last_or_next_location", observation_ids=[])
            if 25 <= i < 40:
                p["position"] = [40, 50]
            if i in (25, 26):
                p.update(method="v2_track_assignment", observation_ids=[str(i)])
                ds = [dict(det, center_plot=[40, 50]) for _ in range(15)]
        if kind == "unclaimed_team_track":
            cells[1]["position"] = [60, 60]
            if i >= 45:
                p.update(
                    position=None,
                    method=None,
                    observation_ids=[],
                    life_state="alive" if i < 59 else "dead",
                )
        f = dict(round_uid="r", video_ms=i * 100, view_valid=True)
        frames.append(dict(f, players=cells))
        ticks.append(dict(f, detections=ds))
    provenance = dict(media_sha256="video", matched_replay_positions_used=False)
    route = dict(
        frames=frames, map_uid="m", roster=roster, provenance=dict(upstream=provenance)
    )
    raw = dict(
        map_uid="m",
        roster=roster,
        frames=frames,
        observations=ticks,
        provenance=provenance,
    )
    source = dict(map_id="m", map_name="haven", media_sha256="video")
    return raw, route, source


@pytest.mark.parametrize(
    "kind",
    [
        "stationary_overlap",
        "moving_overlap",
        "crowded_hud_return",
        "unclaimed_team_track",
    ],
)
def test_observations_are_immutable_and_cuts_block_repairs(kind):
    raw, route, source = fixture(kind)
    saved = deepcopy((raw, route, source))
    (plan,) = proposals(raw, route, source)
    assert saved == (raw, route, source)
    assert plan["reason"] == kind and plan["player_uid"] == "target"
    points = plan["points"]
    assert all(
        dist(a["position"], b["position"])
        <= 0.008 * (b["video_ms"] - a["video_ms"]) + 1e-6
        for a, b in zip(points, points[1:])
    )
    if kind == "unclaimed_team_track":
        assert all(4500 <= p["video_ms"] < 5900 for p in points)
    route["frames"][points[len(points) // 2]["video_ms"] // 100]["cut"] = True
    assert proposals(raw, route, source) == []


def test_missing_evidence_and_competing_guides():
    raw, route, source = fixture("stationary_overlap")
    for tick in raw["observations"][:9]:
        tick["detections"] = []
    assert not proposals(raw, route, source)
    raw, route, source = fixture("moving_overlap")
    for f in route["frames"]:
        f["players"][2]["position"] = f["players"][1]["position"]
    assert not proposals(raw, route, source)
    raw, route, source = fixture("crowded_hud_return")
    raw["observations"][25]["detections"] = raw["observations"][25]["detections"][:9]
    assert not proposals(raw, route, source)


def test_unclaimed_track_requires_repeated_identity_across_gap():
    raw, route, source = fixture("unclaimed_team_track")
    for tick in raw["observations"][45:]:
        tick["detections"][0]["visual_identity_scores"] = {"other": 0.7}
    assert not proposals(raw, route, source)


def test_reject_mismatches_teleports_and_replay_labels():
    raw, route, source = fixture("moving_overlap")
    assert not proposals(raw, route, dict(source, map_name="Bind"))
    raw["visual_relocations"] = [dict(player_uid="target", video_ms=4000)]
    assert not proposals(raw, route, source)
    with pytest.raises(ValueError):
        proposals(raw, route, dict(source, media_sha256="wrong"))
    raw["observations"][3]["round_uid"] = "other"
    with pytest.raises(ValueError):
        proposals(raw, route, source)
    raw["provenance"]["matched_replay_positions_used"] = True
    with pytest.raises(ValueError):
        proposals(raw, route, source)
