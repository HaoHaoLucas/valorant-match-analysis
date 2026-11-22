from copy import deepcopy

import pytest

from src.vod_enrichment import trajectory_route_terminal_centers as terminal


@pytest.mark.parametrize(
    "case",
    [
        "isolated",
        "compact",
        "branches",
        "enemy_color",
        "named_teammate",
        "no_root",
        "reviewed",
        "cut",
        "late_gap",
        "new_life",
        "no_death",
    ],
)
def test_terminal_motion_requires_an_isolated_path_up_to_a_named_death(case):
    routes, raw, center_frames = [], [], []
    roster = [
        dict(player_uid="x", team_uid="left"),
        dict(player_uid="y", team_uid="left"),
    ]
    for t in range(0, 2201, 200):
        xy = [20 + t / 200, 40]
        detected = dict(id=f"center{t}", position=xy, color="blue")
        other = dict(player_uid="y", position=None, life_state="alive")
        x = dict(
            player_uid="x",
            position=[20, 40],
            position_source="prior_only",
            life_state="alive",
            identity_status="ambiguous",
            method="one_sided_visual_prior",
            life_segment_id="original",
        )
        if t == 0:
            x.update(
                method="input_reconstruction",
                position_source="observed",
                identity_status="assigned",
                observation_ids=[detected["id"]],
            )
            if case == "no_root":
                x["identity_status"] = "ambiguous"
        if t >= 2000:
            x.update(
                method="input_reconstruction"
                if case == "no_death"
                else "named_opponent_killfeed",
                position=None,
                life_state="dead",
                position_source=None,
            )
        if t == 800:
            if case == "reviewed":
                x["provenance"] = dict(human_confirmed=True)
            if case == "new_life":
                x["life_segment_id"] = "respawn"
            if case == "named_teammate":
                other.update(
                    position=xy,
                    identity_status="assigned",
                    position_source="observed",
                    observation_ids=[detected["id"]],
                )
            if case == "enemy_color":
                detected["color"] = "red"
        frame = dict(
            video_ms=t, view_valid=(case != "cut" or t != 800), players=[x, other]
        )
        routes.append(deepcopy(frame))
        raw.append(frame)
        centers = [detected]
        if t == 800 and case in ("branches", "compact"):
            centers.append(
                dict(
                    id="second",
                    position=[xy[0], xy[1] + (3.0 if case == "branches" else 0.5)],
                    color=None,
                )
            )
        if case != "late_gap" or t < 1400:
            center_frames.append(dict(video_ms=t, detections=centers))
    before = deepcopy(routes)
    report = terminal.apply(
        dict(frames=routes),
        dict(roster=roster, frames=raw),
        dict(avatar_diameter_px=3, registration=dict(rect=[0, 0, 100, 100])),
        dict(frames=center_frames, team_colors=dict(blue="left", red="right")),
    )
    if case not in ("isolated", "compact"):
        assert not report and routes == before
        return
    assert len(report) == 1
    assert raw == before
    assert routes[0] == before[0] and routes[-2:] == before[-2:]
    for f in routes[1:-2]:
        s = f["players"][0]
        assert (
            s["method"] == "terminal_visible_center_prior"
            and s["identity_status"] == "ambiguous"
        )
        assert s["position_source"] == "prior_only" and not s["observation_ids"]
        assert s["group_evidence_ids"] and s["support"][0]["observation_ids"] == [
            "center0"
        ]
        assert s["position"][0] == pytest.approx(20 + f["video_ms"] / 200)
