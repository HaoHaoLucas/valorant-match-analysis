from copy import deepcopy
import pytest

from src.vod_enrichment import trajectory_route_opposing_overlap as overlap


def fixture(case):
    routes, raw, detections = [], [], []
    teams = {"a": "left", "b": "left" if case == "teammates" else "right", "c": "right"}
    for t in range(0, 4600, 100):
        points = []
        players = []
        for uid, team in teams.items():
            s = dict(
                player_uid=uid,
                life_state="alive",
                life_segment_id=uid + "1",
                position=None,
                position_source=None,
                identity_status="unassigned",
                observation_ids=[],
            )
            if uid == "a" and t <= 600:
                x = 50 if case == "no_approach" else 50 - (600 - t) / 150
                s.update(
                    position=[x, 40],
                    position_source="observed",
                    identity_status="assigned",
                    observation_ids=[uid + str(t)],
                )
            if uid == "b" and (case != "unconfirmed_peer" or t < 1500):
                s.update(
                    position=[50, 40],
                    position_source="observed",
                    identity_status="assigned",
                    observation_ids=[uid + str(t)],
                )
            if case == "third_owner" and uid == "c" and t == 1900:
                s.update(
                    position=[50, 40],
                    position_source="observed",
                    identity_status="assigned",
                    observation_ids=["b1900"],
                )
            players.append(s)
        if t % 200 == 0:
            points = [dict(id="b" + str(t), position=[50, 40])]
            if case == "third_owner" and t == 1800:
                players[2].update(
                    position=[50, 40],
                    position_source="observed",
                    identity_status="assigned",
                    observation_ids=["b1800"],
                )
            if case == "split" and t == 2000:
                points.append(dict(id="branch", position=[50, 43.8]))
            if t <= 600:
                points.append(dict(id="a" + str(t), position=players[0]["position"]))
            detections.append(dict(video_ms=t, detections=points))
        if t > 600 and t < 4400:
            players[0].update(
                position=[min(70, 50 + (t - 600) * 0.01), 40],
                position_source="prior_only",
                identity_status="ambiguous",
                method="inferred_prior_path",
            )
        if t >= 4400:
            players[0].update(
                position=None,
                life_state="dead",
                method="no_location"
                if case == "no_death"
                else "named_opponent_killfeed",
            )
        if t == 1200 and case == "review":
            players[0]["provenance"] = {"human_confirmed": True}
        if case == "peer_died" and 2000 <= t < 2300:
            players[1]["life_state"] = "dead"
        if (
            case in ("camera", "unknown", "respawn", "unproven_camera")
            and 1600 <= t < 2000
        ):
            players[0].update(
                life_state="unknown", life_segment_id=None, break_before=True
            )
        if case == "respawn" and 2000 <= t < 4400:
            players[0]["life_segment_id"] = "a2"
        f = dict(video_ms=t, view_valid=True, players=players)
        original = deepcopy(f)
        if case in ("camera", "unproven_camera", "respawn") and t == 1600:
            original.update(view_valid=False, validity={"cut": True})
            f.update(
                validity=dict(source_picture_cut=True, cut=False),
                overlay_continuity_index=0,
            )
        raw.append(original)
        routes.append(f)
    overlays = (
        [] if case == "unproven_camera" else [dict(support_pts=[1500, 1600, 1700])]
    )
    return (
        dict(frames=routes, overlay_continuity=overlays),
        dict(
            frames=raw,
            roster=[dict(player_uid=u, team_uid=team) for u, team in teams.items()],
        ),
        dict(avatar_diameter_px=2, registration=dict(rect=[0, 0, 100, 100])),
        dict(frames=detections),
    )


@pytest.mark.parametrize(
    "case",
    [
        "shared",
        "camera",
        "unknown",
        "respawn",
        "unproven_camera",
        "split",
        "review",
        "third_owner",
        "no_death",
        "teammates",
        "no_approach",
        "unconfirmed_peer",
        "peer_died",
    ],
)
def test_opposing_portrait_requires_local_evidence_and_preserves_measurements(case):
    routes, raw, source, centers = fixture(case)
    original = deepcopy(routes)
    changes = overlap.apply(routes, raw, source, centers)
    if case not in ("shared", "camera"):
        assert not changes and routes == original
        return
    assert len(changes) == 1
    for original_frame, frame in zip(original["frames"], routes["frames"]):
        t = frame["video_ms"]
        assert frame["players"][1:] == original_frame["players"][1:]
        before = original_frame["players"][0]
        after = frame["players"][0]
        if 600 < t < 4400:
            assert after["position"] == [50, 40]
            assert after["identity_candidates"] == ["a", "b"]
            assert after["life_state"] == before["life_state"]
            assert after["conditional_alive"] == (before["life_state"] == "unknown")
            assert (
                after["identity_status"] == "ambiguous" and not after["observation_ids"]
            )
            if t % 200 == 0 and not (case == "camera" and t == 1600):
                assert after["position_source"] == "group_shared"
                assert after["group_evidence_ids"] == ["b" + str(t)]
            elif t > 4200:
                assert after["position_source"] == "prior_only"
            else:
                assert after["position_source"] == "interpolated"
        else:
            assert before == after
