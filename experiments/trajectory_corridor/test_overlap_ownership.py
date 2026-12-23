"""A companion must be independently visible before it can guide a review."""

from copy import deepcopy
from itertools import pairwise
from math import dist

import pytest

from .overlap_ownership import proposals


def _capture(kind="return"):
    roster = [
        dict(player_uid=u, team_uid=team, agent=agent)
        for u, team, agent in (
            ("target", "A", "sage"),
            ("peer", "A", "sova"),
            ("rival", "B", "sage"),
        )
    ]
    frames = []
    ticks = []
    for i in range(41):
        cells = []
        ds = []
        for uid, x, team in (
            ("target", 20, "A"),
            ("peer", 21, "A"),
            ("rival", 77, "B"),
        ):
            did = f"{uid}-{i}"
            p = dict(
                player_uid=uid,
                life_state="alive",
                identity_status="assigned",
                method="v2_track_assignment",
                observation_ids=[did],
                position=[x, 20],
            )
            d = dict(
                detection_id=did,
                visual_team_uid=team,
                center_plot=[x, 20],
                visual_identity_scores={uid: 0.95},
                detector_score=0.95,
            )
            if uid == "target" and i not in (0, 40):
                if kind == "shared" and i <= 6:
                    p.update(
                        method="v2_visible_team_group",
                        position=[21, 20],
                        identity_status="ambiguous",
                        observation_ids=[f"peer-{i}"],
                        identity_candidates=["target", "peer"],
                    )
                    d = None
                elif i in (19, 20):
                    p.update(position=[77, 20], identity_status="ambiguous")
                    if kind == "mirror":
                        p["observation_ids"] = [f"rival-{i}"]
                        d = None
                    else:
                        d.update(
                            center_plot=[77, 20], visual_identity_scores={"target": 0.4}
                        )
                else:
                    p.update(
                        method="v2_last_or_next_location",
                        observation_ids=[],
                        identity_status="ambiguous",
                        position=[77, 20],
                    )
                    if kind != "return" or i not in (14, 15, 16):
                        d = None
            cells.append(p)
            if d:
                ds.append(d)
        f = dict(round_uid="r", video_ms=100 * i, view_valid=True)
        frames.append(dict(f, players=cells))
        ticks.append(dict(f, detections=ds))
    origin = dict(matched_replay_positions_used=False, media_sha256="video")
    route = dict(
        roster=roster, frames=frames, map_uid="m", provenance={"upstream": origin}
    )
    raw = dict(
        roster=roster, frames=frames, map_uid="m", provenance=origin, observations=ticks
    )
    return raw, route, dict(map_name="ascent", map_id="m", media_sha256="video")


@pytest.mark.parametrize(
    ("kind", "reason", "start"),
    [
        ("return", "companion_portrait_return", 0),
        ("mirror", "companion_mirror_collision", 0),
        ("shared", "shared_portrait_outlier", 600),
    ],
)
def test_recovery_stays_on_native_grid_and_does_not_change_the_capture(
    kind, reason, start
):
    args = _capture(kind)
    before = deepcopy(args)
    (plan,) = proposals(*args)
    assert args == before
    assert (plan["player_uid"], plan["guide"], plan["reason"]) == (
        "target",
        "peer",
        reason,
    )
    assert plan["start_ms"] == start and plan["end_ms"] == 4000
    pts = plan["points"]
    assert [v["video_ms"] for v in pts] == list(range(start + 100, 4000, 100))
    assert all(dist(v["position"], [21, 20]) <= 1 for v in pts)
    assert all(dist(a["position"], b["position"]) <= 0.800001 for a, b in pairwise(pts))


@pytest.mark.parametrize(
    "risk",
    [
        "cut",
        "replay",
        "dead",
        "segment",
        "relocation",
        "bind",
        "invalid_guide",
        "rival_detection",
        "other_guide",
        "wrong_id",
    ],
)
def test_reject_conflicting_evidence(risk):
    raw, route, source = _capture()
    f = route["frames"][21]
    if risk == "cut":
        f["cut"] = True
    if risk == "replay":
        f["validity"] = {"broadcast_replay": True}
    if risk == "dead":
        f["players"][0]["life_state"] = "dead"
    if risk == "segment":
        for j in [20, 21]:
            route["frames"][j]["players"][1]["life_segment_id"] = j
    if risk == "relocation":
        raw["possible_visual_relocations"] = [dict(player_uid="target", video_ms=1600)]
    if risk == "bind":
        source["map_name"] = "Bind"
    if risk == "invalid_guide":
        for t in raw["observations"]:
            for d in t["detections"]:
                if "peer" in d["visual_identity_scores"]:
                    d["visual_team_uid"] = None
    if risk == "rival_detection":
        raw["observations"][19]["detections"][0]["visual_identity_scores"] = {
            "target": 0.99
        }
    if risk == "other_guide":
        raw["roster"][2]["team_uid"] = "A"
        for f in route["frames"]:
            f["players"][2]["position"] = [22, 20]
    if risk == "wrong_id":
        raw["observations"][19]["detections"][0]["detection_id"] = "unrelated"
    assert proposals(raw, route, source) == []


def test_single_portrait_or_one_sided_rival_cannot_establish_a_detour():
    raw, route, source = _capture()
    for t in raw["observations"][14:17]:
        t["detections"][0]["detection_id"] = "repeat"
    assert proposals(raw, route, source) == []
    raw, route, source = _capture("mirror")
    for t in raw["observations"][21:]:
        t["detections"][-1]["visual_team_uid"] = None
    assert proposals(raw, route, source) == []


def test_shared_entry_requires_a_sustained_contact_and_no_teleport_capability():
    raw, route, source = _capture("shared")
    raw["roster"][0]["agent"] = "omen"
    assert proposals(raw, route, source) == []
    raw, route, source = _capture("shared")
    route["frames"][3]["players"][0]["identity_candidates"] = ["peer"]
    assert proposals(raw, route, source) == []


@pytest.mark.parametrize("invalid", ["media", "duplicate", "foreign", "labels"])
def test_mismatched_capture_rejected(invalid):
    raw, route, source = _capture()
    if invalid == "media":
        source["media_sha256"] = "wrong"
    if invalid == "duplicate":
        raw["observations"][5]["video_ms"] = 400
    if invalid == "foreign":
        raw["observations"][15]["round_uid"] = "other"
    if invalid == "labels":
        raw["provenance"]["matched_replay_positions_used"] = True
    with pytest.raises(ValueError):
        proposals(raw, route, source)
