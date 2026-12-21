"""Recover an isolated opponent assignment only with a unique covering teammate."""

from copy import deepcopy

import pytest

from test_trajectory_sustained import Floor, example
from src.vod_enrichment.trajectory_crowd_relink import repair


def sample():
    raw, route, source = example()
    for i, frame in enumerate(route["frames"]):
        target, _, opponent = frame["players"]
        ds = raw["observations"][i]["detections"]
        # The same opposing portrait is clearly visible on both sides of
        # a brief switch. The player is obscured by their moving teammate.
        opponent["position"] = [52, 48]
        ds[-1]["center_plot"] = [52, 48]
        if not 6 <= i <= 32:
            continue
        ds[:] = [x for x in ds if "target" not in x["visual_identity_scores"]]
        target.update(
            position=[52, 48],
            position_source="interpolated",
            observation_ids=[],
            support_ids=["disputed-16", "disputed-17"],
            method="v2_bracket",
        )
        if i in (16, 17):
            oid = f"disputed-{i}"
            opponent.update(observation_ids=[], position_source="interpolated")
            ds.pop()
            target.update(
                observation_ids=[oid],
                position_source="tracked",
                support_ids=[],
                method="v2_track_assignment",
            )
            ds.append(
                dict(
                    detection_id=oid,
                    center_plot=[52, 48],
                    detector_score=0.8,
                    visual_team_uid=None,
                    visual_identity_scores={"target": 0.65},
                )
            )
    raw["frames"] = deepcopy(route["frames"])
    return raw, route, source


def test_opponent_switch_is_relinked_without_transferring_observations():
    raw, route, source = sample()
    before = deepcopy(route)
    capture = deepcopy(raw)
    report = repair(raw, route, source, surface=Floor())
    assert report["applied_cells"] == 27
    assert report["windows"][0]["reason"] == "opponent_crossing"
    assert report["windows"][0]["foreground"] == ["peer"]
    assert raw == capture
    for i, (frame, old) in enumerate(
        zip(route["frames"], before["frames"], strict=True)
    ):
        if not 6 <= i <= 32:
            assert frame == old
            continue
        assert frame["players"][1:] == old["players"][1:]
        p = frame["players"][0]
        assert p["position"][0] < 25
        assert p["identity_status"] == "ambiguous"
        assert p["position_source"] == "extrapolated"
        assert not p["observation_ids"]
        assert any(oid.startswith("peer-") for oid in p["support_ids"])
        assert not any(oid.startswith("disputed-") for oid in p["support_ids"])
    assert repair(raw, route, source, surface=Floor())["applied_cells"] == 0


@pytest.mark.parametrize(
    "case",
    [
        "opponent",
        "peer",
        "death",
        "cut",
        "raw_cut",
        "named",
        "conflict",
        "foreign",
        "human",
        "teleport",
        "source",
        "anchor",
        "peer_cut",
        "competitor",
    ],
)
def test_relink_requires_independent_continuous_evidence(case):
    raw, route, source = sample()
    p, peer, _ = route["frames"][20]["players"]
    if case == "opponent":
        route["frames"][15]["players"][2]["observation_ids"] = []
    elif case == "peer":
        route["frames"][5]["players"][1]["position"] = [50, 50]
    elif case == "death":
        p["life_state"] = "dead"
    elif case == "cut":
        route["frames"][20]["cut"] = True
    elif case == "raw_cut":
        raw["frames"][20]["cut"] = True
    elif case == "named":
        raw["observations"][20]["detections"][0]["named_pov_evidence"] = {
            "player_uid": "target"
        }
    elif case == "conflict":
        raw["observations"][20]["detections"].append(
            dict(
                detection_id="other",
                center_plot=[40, 60],
                detector_score=0.95,
                visual_identity_scores={"target": 0.98},
                visual_team_uid="A",
            )
        )
    elif case == "foreign":
        route["frames"][39]["players"][2]["identity_support_ids"] = ["disputed-16"]
    elif case == "human":
        p["provenance"] = {"human_confirmed": True}
    elif case == "teleport":
        p["verified_displacement"] = True
    elif case == "source":
        source["media_sha256"] = "another"
    elif case == "anchor":
        for item in raw["observations"][:6]:
            item["detections"][0]["visual_identity_scores"] = {}
    elif case == "peer_cut":
        peer["break_before"] = True
    elif case == "competitor":
        for item in raw["observations"][18:]:
            item["detections"][-1]["visual_identity_scores"] = {}
    before = deepcopy(route)
    assert not repair(raw, route, source, surface=Floor())["applied_cells"]
    assert route == before


def test_two_equally_supported_teammates_block_relink():
    raw, route, source = sample()
    route["roster"].append(dict(player_uid="second", team_uid="A", agent="second"))
    for frame, tick in zip(route["frames"], raw["observations"], strict=True):
        peer = deepcopy(frame["players"][1])
        oid = f"second-{frame['video_ms']}"
        peer.update(player_uid="second", observation_ids=[oid])
        frame["players"].append(peer)
        tick["detections"].append(
            dict(
                detection_id=oid,
                center_plot=peer["position"],
                detector_score=0.98,
                visual_team_uid="A",
                visual_identity_scores={"second": 0.98},
            )
        )
    raw["frames"] = deepcopy(route["frames"])
    before = deepcopy(route)
    assert not repair(raw, route, source, surface=Floor())["applied_cells"]
    assert route == before
