import copy
from types import SimpleNamespace

import numpy as np

from src.vod_enrichment import trajectory_route_camera_peers as peers


def a(t, x, y):
    return dict(video_ms=t, position=[x, y])


def scene():
    anchor = a(0, 20, 20)
    edge = dict(velocity=[0.002, 0], decay_ms=900, support_ms=[0, -125, -250])
    teammates = dict(
        left=dict(before=a(0, 18, 20), after=a(5000, 18, 22)),
        right=dict(before=a(0, 22, 20), after=a(5000, 22, 22)),
    )
    return anchor, edge, teammates


def test_only_two_independent_teammates_can_move_a_single_sided_estimate():
    anchor, edge, records = scene()
    group = peers.fit(anchor, True, records, 4)
    assert set(group["support"]) == set(records)
    assert peers.position(anchor, edge, group, 0) == anchor["position"]
    assert peers.position(anchor, edge, group, 4000)[1] > 21
    assert peers.feasible(anchor, edge, group, 5000, None)
    wall = SimpleNamespace(distance_at=lambda xy: int(20.5 < xy[1] < 21.5))
    assert not peers.feasible(anchor, edge, group, 5000, wall)
    for invalid in (
        {"left": records["left"]},
        {"left": records["left"], "right": records["left"]},
        {"left": records["left"], "right": dict(before=a(0, 22, 20), after=None)},
        {
            "left": records["left"],
            "right": dict(before=a(0, 22, 20), after=a(5000, 68, 50)),
        },
    ):
        assert peers.fit(anchor, True, invalid, 4) is None


def test_opposing_players_and_missing_or_measured_cells_are_preserved():
    anchor, edge, other = scene()
    report = dict(
        players=dict(u=dict(before=anchor, after=None, edge_motion=edge), **other)
    )
    source = dict(
        registration=dict(rect=[0, 0, 100, 100], homography=np.eye(3).tolist()),
        avatar_diameter_px=4,
    )
    roster = [
        dict(player_uid=u, team_uid=t)
        for u, t in (("u", "A"), ("left", "A"), ("right", "B"))
    ]
    estimate = dict(
        position=[21, 20],
        method="camera_gap_forward_motion",
        identity_status="ambiguous",
        position_source="prior_only",
    )
    frames = [
        dict(
            video_ms=2000,
            players=[
                dict(player_uid="u", position=None, camera_gap_estimate=estimate),
                dict(player_uid="left", position=[18, 21]),
            ],
        )
    ]
    expected = copy.deepcopy(frames)
    peers.apply(report, frames, roster, source, None)
    assert expected == frames
    roster[-1]["team_uid"] = "A"
    peers.apply(report, frames, roster, source, None)
    assert (
        estimate["method"] == "camera_gap_teammate_motion"
        and estimate["position"][1] > 20
    )
    assert (
        estimate["identity_status"] == "ambiguous"
        and estimate["position_source"] == "prior_only"
    )
    assert (
        frames[0]["players"][0]["position"] is None
        and frames[0]["players"][1] == expected[0]["players"][1]
    )
