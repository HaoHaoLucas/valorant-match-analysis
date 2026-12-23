"""A shared portrait is not proof of a switch between opposing players."""

import sys
from copy import deepcopy
from hashlib import sha256

import orjson
import pytest

from .mirrored_brackets import main, proposals


@pytest.fixture
def example():
    roster = [
        dict(player_uid="lost", team_uid="a", agent="raze"),
        dict(player_uid="rival", team_uid="b", agent="raze"),
        dict(player_uid="ally", team_uid="a", agent="sage"),
        dict(player_uid="other", team_uid="a", agent="sova"),
    ]
    frames = []
    for i in range(61):
        players = []
        for p, x in zip(roster, (15, 50, 16, 90)):
            uid = p["player_uid"]
            cell = dict(
                player_uid=uid,
                position=[x, 50],
                life_state="alive",
                observation_ids=[f"{uid}-{i}"],
                identity_status="assigned",
                method="v2_track_assignment",
            )
            if uid == "lost":
                if 0 < i < 40:
                    cell.update(
                        position=[15 + i * 35 / 40, 50],
                        identity_status="ambiguous",
                        observation_ids=[],
                        method="v2_bracket",
                    )
                if i == 40:
                    cell.update(position=[50, 50], observation_ids=["rival-40"])
                if 40 < i < 60:
                    cell.update(
                        position=None,
                        identity_status="unassigned",
                        observation_ids=[],
                        method=None,
                    )
            players.append(cell)
        frames.append(
            dict(round_uid="m-r001", video_ms=i * 100, view_valid=True, players=players)
        )
    return dict(map_uid="m", roster=roster, frames=frames), dict(
        map_id="m", map_name="split"
    )


def test_proposal_is_separate_and_excludes_invalid_frames(example):
    route, source = example
    missing = deepcopy(route["frames"][43])
    missing.update(video_ms=4250, view_valid=False)
    route["frames"].insert(43, missing)
    original = deepcopy(route)
    (plan,) = proposals(route, source)
    assert route == original
    assert (plan["player_uid"], plan["mirror"], plan["guide"]) == (
        "lost",
        "rival",
        "ally",
    )
    assert (plan["start_ms"], plan["contested_ms"], plan["end_ms"]) == (0, 4000, 6000)
    points = {p["video_ms"]: p["position"] for p in plan["points"]}
    assert set(points) == set(range(100, 6000, 100))
    assert points[4000] == [16, 50]


@pytest.mark.parametrize(
    "fault",
    [
        "portal",
        "teleport",
        "short",
        "cut",
        "replay",
        "dropout",
        "death",
        "new_life",
        "far",
        "shared_only",
        "weak_return",
        "no_return",
        "no_guide",
        "two_guides",
        "close_return",
    ],
)
def test_unconfirmed_contact_abstains(example, fault):
    route, source = example
    fs = route["frames"]
    if fault == "portal":
        source["map_name"] = "Bind"
    elif fault == "teleport":
        for p in route["roster"][:2]:
            p["agent"] = "yoru"
    elif fault == "short":
        fs[10]["players"][0]["identity_status"] = "assigned"
    elif fault == "cut":
        fs[21]["cut"] = True
    elif fault == "replay":
        fs[42]["broadcast_replay"] = True
    elif fault == "dropout":
        fs[22]["view_valid"] = fs[23]["view_valid"] = False
    elif fault == "death":
        fs[44]["players"][0]["life_state"] = "dead"
    elif fault == "new_life":
        for f in fs:
            f["players"][0]["life_segment_id"] = int(f["video_ms"] > 3000)
    elif fault == "far":
        fs[40]["players"][1]["position"] = [60, 50]
    elif fault == "shared_only":
        for f in fs[41:]:
            f["players"][1]["observation_ids"] = []
    elif fault == "weak_return":
        fs[60]["players"][0]["identity_status"] = "ambiguous"
    elif fault == "no_return":
        fs.pop()
    elif fault == "no_guide":
        for f in fs[25:31]:
            f["players"][2]["observation_ids"] = []
    elif fault == "two_guides":
        for f in fs:
            f["players"][3]["position"] = [17, 50]
    elif fault == "close_return":
        fs[60]["players"][0]["position"] = [49, 50]
    assert proposals(route, source) == []


def test_grid_binding_and_cli(example, tmp_path, monkeypatch):
    route, source = example
    paths = [tmp_path / name for name in ("route", "config", "review")]
    payload = orjson.dumps(route)
    paths[0].write_bytes(payload)
    paths[1].write_bytes(orjson.dumps(dict(sources={"m": source})))
    monkeypatch.setattr(sys, "argv", ["review", *map(str, paths)])
    main()
    result = orjson.loads(paths[2].read_bytes())
    assert result["status"] == "review_only" and len(result["proposals"]) == 1
    assert result["routes_sha256"] == sha256(payload).hexdigest()
    with pytest.raises(FileExistsError):
        main()
    with pytest.raises(ValueError, match="map"):
        proposals(route, dict(source, map_id="different"))
    route["frames"][1]["video_ms"] = 0
    with pytest.raises(ValueError, match="grid"):
        proposals(route, source)


def test_motion_limits_are_time_based_and_can_reject_unreachable_endpoints():
    from .mirrored_brackets import _limit_motion

    points = [
        dict(video_ms=50, position=[3, 0]),
        dict(video_ms=200, position=[2, 0]),
    ]
    assert _limit_motion(points, (0, [0, 0]), (300, [2, 0]))
    assert points[0]["position"] == pytest.approx([0.4, 0])
    assert points[1]["position"] == pytest.approx([1.6, 0])
    assert not _limit_motion(points, (0, [0, 0]), (300, [10, 0]))


def test_distinct_mirror_observations_and_media_are_required(example):
    route, source = example
    for f in route["frames"]:
        f["players"][1]["observation_ids"] = ["repeated"]
    assert not proposals(route, source)
    route["provenance"] = {"upstream": {"media_sha256": "recording"}}
    with pytest.raises(ValueError, match="video"):
        proposals(route, dict(source, media_sha256="another"))
