"""A remote background track must not displace a confirmed stationary player."""

from copy import deepcopy

import pytest

from . import surface_stationary as review


class Surface:
    def distance_at(self, xy):
        return 5.0 if xy[0] > 80 else 0.0


@pytest.fixture
def capture(monkeypatch):
    monkeypatch.setattr(review, "load", lambda *_: Surface())
    roster = [
        dict(player_uid=uid, agent=agent, team_uid="A")
        for uid, agent in [("p", "chamber"), ("q", "sage")]
    ]
    frames, ticks = [], []
    for i in range(30):
        stamp = dict(video_ms=i * 80, round_uid="m-r001", view_valid=True)
        key = f"d{i}"
        remote = 5 <= i < 25
        xy = [30.0, 45.0]
        d = dict(
            detection_id=key,
            center_plot=xy,
            visual_team_uid="A",
            detector_score=0.82,
            visual_identity_scores={"p": 0.15 if remote else 0.95},
        )
        ticks.append(dict(stamp, detections=[d]))
        frames.append(
            dict(
                stamp,
                players=[
                    dict(
                        player_uid="p",
                        position=[91, 50] if remote else xy,
                        life_state="alive",
                        position_source="tracked" if remote else "observed",
                        observation_ids=[] if remote else [key],
                        identity_status="ambiguous" if remote else "assigned",
                    ),
                    dict(
                        player_uid="q",
                        position=[15, 30],
                        life_state="alive",
                        observation_ids=[],
                    ),
                ],
            )
        )
    prov = dict(media_sha256="video", matched_replay_positions_used=False)
    route = dict(
        frames=frames, map_uid="m", roster=roster, provenance={"upstream": prov}
    )
    raw = dict(
        frames=deepcopy(frames),
        observations=ticks,
        map_uid="m",
        roster=roster,
        provenance=prov,
    )
    return (
        raw,
        route,
        dict(map_id="m", map_name="lotus", media_sha256="video", roster=roster),
    )


def test_preserve_ownership_life_and_native_grid(capture):
    frozen = deepcopy(capture)
    (window,) = review.proposals(*capture)
    assert capture == frozen
    assert window["player_uid"] == "p"
    assert window["points"] == [
        dict(video_ms=i * 80, position=[30, 45]) for i in range(5, 25)
    ]


@pytest.mark.parametrize(
    "fault",
    [
        "unregistered",
        "team_view",
        "portal_map",
        "safe_distance",
        "nearby",
        "no_return",
        "missing_left",
        "missing_right",
        "missing_votes",
        "shared_anchor",
        "no_identity",
        "wrong_winner",
        "wrong_team",
        "disputed",
        "competition",
        "shared",
        "owned",
        "suppressed",
        "pov",
        "pov_elsewhere",
        "arc",
        "duplicate",
        "long_dropout",
        "raw_cut",
        "tick_replay",
        "route_cut",
        "dead",
        "life",
        "native_life",
        "native_roster",
        "confirmed",
        "native_displacement",
        "possible_jump",
        "return_jump",
    ],
)
def test_veto(capture, monkeypatch, fault):
    raw, route, source = capture
    fs = route["frames"]
    ticks = raw["observations"]
    box = ticks[12]["detections"][0]
    if fault == "unregistered":
        monkeypatch.setattr(review, "load", lambda *_: None)
    elif fault == "team_view":
        raw["minimap_team_uid"] = "A"
    elif fault == "portal_map":
        source["map_name"] = "bind"
    elif fault == "safe_distance":
        monkeypatch.setattr(Surface, "distance_at", lambda *_: 0.7)
    elif fault == "nearby":
        for f in fs[5:25]:
            f["players"][0]["position"] = [36, 45]
        monkeypatch.setattr(Surface, "distance_at", lambda _, p: 3 if p[0] > 35 else 0)
    elif fault == "no_return":
        for f in fs[25:]:
            f["players"][0]["position"] = [91, 50]
    elif fault in ("missing_left", "missing_right"):
        for f in fs[:5] if fault == "missing_left" else fs[25:]:
            f["players"][0]["identity_status"] = "ambiguous"
    elif fault == "missing_votes":
        for tick in ticks[5:25]:
            tick["detections"][0]["visual_identity_scores"] = {"p": 0.001}
    elif fault == "shared_anchor":
        for f in fs[:5]:
            f["players"][1]["observation_ids"] = f["players"][0]["observation_ids"]
    elif fault == "no_identity":
        del box["visual_identity_scores"]
    elif fault == "wrong_winner":
        box["visual_identity_scores"]["q"] = 0.16
    elif fault == "wrong_team":
        box["visual_team_uid"] = "B"
    elif fault == "disputed":
        ticks[12]["detections"].append(dict(box, detection_id="extra"))
    elif fault == "competition":
        for i in (10, 15):
            ticks[i]["detections"].append(
                dict(
                    box,
                    detection_id=f"other-{i}",
                    center_plot=[45, 60],
                    visual_identity_scores={"p": 0.9},
                )
            )
    elif fault == "shared":
        box["shared_uids"] = ["q"]
    elif fault == "owned":
        fs[12]["players"][1]["observation_ids"] = [box["detection_id"]]
    elif fault == "suppressed":
        box["suppressed_uids"] = ["p"]
    elif fault == "pov":
        box["named_pov_evidence"] = {"player_uid": "q"}
    elif fault == "pov_elsewhere":
        ticks[12]["detections"].append(
            dict(
                box,
                detection_id="outside",
                center_plot=[91, 52],
                named_pov_evidence={"player_uid": "p"},
            )
        )
    elif fault == "arc":
        box["native_arc_evidence"] = {"team_uid": "B"}
    elif fault == "duplicate":
        box["detection_id"] = ticks[11]["detections"][0]["detection_id"]
    elif fault == "long_dropout":
        del ticks[10:15]
    elif fault == "raw_cut":
        raw["frames"][12]["cut"] = True
    elif fault == "tick_replay":
        ticks[12]["validity"] = {"broadcast_replay": True}
    elif fault == "route_cut":
        fs[12]["cut"] = True
    elif fault == "dead":
        fs[12]["players"][0]["life_state"] = "dead"
    elif fault in ("life", "native_life"):
        for n, f in enumerate(fs if fault == "life" else raw["frames"]):
            f["players"][0]["life_segment_id"] = 1 + int(n >= 15)
    elif fault == "native_roster":
        raw["frames"][10]["players"].pop()
    elif fault == "confirmed":
        fs[12]["players"][0]["provenance"] = {"human_confirmed": True}
    elif fault == "native_displacement":
        raw["frames"][12]["players"][0]["verified_displacement"] = True
    elif fault == "possible_jump":
        raw["possible_visual_relocations"] = [
            dict(player_uid="p", video_ms=2800, previous_video_ms=1500)
        ]
    elif fault == "return_jump":
        raw["visual_relocations"] = [dict(player_uid="p", video_ms=2050)]
    assert not review.proposals(*capture)


def test_bad_media_binding(capture):
    capture[2]["media_sha256"] = "other"
    with pytest.raises(ValueError):
        review.proposals(*capture)
