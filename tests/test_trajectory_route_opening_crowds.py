from copy import deepcopy
import pytest
from src.vod_enrichment import trajectory_route_opening_crowds as crowds


def state(uid):
    return dict(
        player_uid=uid,
        position=None,
        position_source=None,
        life_state="alive",
        identity_status="unassigned",
    )


@pytest.mark.parametrize(
    "case",
    [
        "supported",
        "cut",
        "reviewed",
        "no_teammate",
        "conflicting_claim",
        "other_team",
        "named_prior",
        "two_branches",
        "new_life",
    ],
)
def test_opening_position_is_a_prior_supported_by_the_visible_crowd(case):
    roster = [
        dict(player_uid="u", team_uid="A"),
        dict(player_uid="v", team_uid="A" if case != "other_team" else "B"),
    ]
    if case == "conflicting_claim":
        roster.append(dict(player_uid="w", team_uid="B"))
    raw = []
    routes = []
    centers = []
    for t in range(-200, 3201, 200):
        u, v = state("u"), state("v")
        if t >= 0 and case != "no_teammate":
            v.update(
                position=[42, 50],
                position_source="observed",
                identity_status="assigned",
                observation_ids=[f"v{t}"],
            )
        if t >= 3000:
            u.update(
                position=[42, 50],
                position_source="observed",
                identity_status="assigned",
                observation_ids=[f"u{t}"],
            )
        original = dict(
            video_ms=t,
            view_valid=t >= 0 and (case != "cut" or t != 1000),
            round_uid="map-r001",
            players=[u, v],
        )
        if case == "conflicting_claim":
            original["players"].append(dict(v, player_uid="w"))
        raw.append(original)
        frame = deepcopy(original)
        s = frame["players"][0]
        if 0 <= t < 3000:
            s.update(
                position=[42 if t >= 2600 else 30, 50],
                method="one_sided_visual_prior",
                position_source="prior_only",
            )
        if case == "reviewed" and t == 200:
            s["provenance"] = dict(human_confirmed=True)
        if case == "new_life":
            s["life_segment_id"] = "a" if t < 1400 else "b"
        if case == "named_prior" and t == 0:
            s.update(position_source="observed", method="input_reconstruction")
        routes.append(frame)
        if t >= 0:
            points = [dict(id=f"v{t}", position=[42, 50], color=None)]
            if case == "two_branches":
                points.append(
                    dict(
                        id=f"branch{t}",
                        position=[42 + min(5.0, (3000 - t) / 300), 50],
                        color=None,
                    )
                )
            centers.append(dict(video_ms=t, detections=points))
    source = dict(avatar_diameter_px=4, registration=dict(rect=[0, 0, 100, 100]))
    doc = dict(roster=roster, frames=routes)
    baseline = deepcopy(doc)
    reports = crowds.apply(
        doc,
        dict(frames=raw, roster=roster),
        source,
        dict(frames=centers, team_colors={}),
    )
    if case != "supported":
        assert not reports and doc == baseline
        return
    assert len(reports) == 1
    first = doc["frames"][1]["players"][0]
    assert first["position"] == [42, 50] and first["position_source"] == "prior_only"
    assert first["identity_status"] == "ambiguous" and first["identity_candidates"] == [
        "u",
        "v",
    ]
    assert first["group_evidence_ids"] and first["support"][0]["observation_ids"] == [
        "u3000"
    ]
    assert all(
        f["players"][1] == g["players"][1] for f, g in zip(routes, baseline["frames"])
    )
    assert routes[-2:] == baseline["frames"][-2:]
