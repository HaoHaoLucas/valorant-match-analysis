import pytest

from src.vod_enrichment.trajectory_route_mirror_agents import reject_isolated_bindings


@pytest.mark.parametrize(
    "exception",
    [
        None,
        "reviewed",
        "cut",
        "new_life",
        "moving_opponent",
        "shared_detection",
        "two_alternatives",
        "missing_witness",
        "no_alternative",
        "different_agent",
    ],
)
def test_release_only_an_isolated_mirror_binding(exception):
    roster = [
        dict(player_uid="a", team_uid="one", agent="omen"),
        dict(
            player_uid="b",
            team_uid="two",
            agent="jett" if exception == "different_agent" else "omen",
        ),
    ]
    frames, observations = [], []
    for t in range(0, 1201, 200):
        detections = []
        players = []
        for uid in ("a", "b"):
            x = None
            if uid == "a" and t in (0, 600, 1200):
                x = 100 if t == 600 else 30
            if uid == "b" and t in (200, 400, 800, 1000):
                x = 130 if exception == "moving_opponent" and t == 200 else 100
                if exception == "missing_witness" and t == 1000:
                    x = None
            key = f"{uid}{t}"
            p = dict(player_uid=uid, life_state="alive", position=None)
            if x is not None:
                detections.append(
                    dict(detection_id=key, center_px=[x, 25], detector_score=0.92)
                )
                p.update(
                    observation_ids=[key],
                    position=[x / 2, 12.5],
                    position_source="observed",
                    identity_status="assigned",
                )
            if t == 600 and exception == "reviewed":
                p["provenance"] = dict(human_confirmed=True)
            if t == 600 and uid == "b" and exception == "shared_detection":
                p["observation_ids"] = ["a600"]
            if exception == "new_life" and uid == "a" and t >= 600:
                p["life_segment_id"] = "revived"
            players.append(p)
        if t == 600 and exception != "no_alternative":
            detections.append(
                dict(detection_id="near", center_px=[31, 25], detector_score=0.8)
            )
            if exception == "two_alternatives":
                detections.append(
                    dict(detection_id="another", center_px=[29, 25], detector_score=0.8)
                )
        frames.append(
            dict(
                round_uid="r",
                video_ms=t,
                players=players,
                view_valid=exception != "cut" or t != 400,
            )
        )
        observations.append(
            dict(round_uid="r", video_ms=t, view_valid=True, detections=detections)
        )
    bundle = dict(roster=roster, frames=frames)
    result, changes = reject_isolated_bindings(
        bundle, {"avatar_diameter_px": 18}, observations
    )
    if exception:
        assert result is bundle and changes == []
        return
    assert len(changes) == 1 and changes[0]["witness_ids"] == [
        "b200",
        "b400",
        "b800",
        "b1000",
    ]
    assert result["frames"][3]["players"][0]["identity_candidates"] == ["a", "b"]
    assert result["frames"][3]["players"][0]["position"] is None
    assert result["frames"][3]["players"][1] == frames[3]["players"][1]
    assert bundle["frames"][3]["players"][0]["position"] == [50, 12.5]
