import math
from copy import deepcopy

import pytest

from src.vod_enrichment import trajectory_route_team_regions as regions


def scene(kind, conflict):
    roster = [
        dict(player_uid=u, team_uid=t) for u, t in (("subject", "A"), ("peer", "A"), ("enemy", "B"))
    ]
    frames, rows = [], []
    for i in range(17):
        x = 30 + i * 0.2
        players = []
        for u in ("subject", "peer", "enemy"):
            key = f"{u}-{0 if conflict == 'reused' else i}"
            xy = [x, 20] if u == "peer" else [80, 20]
            p = dict(
                player_uid=u,
                position=xy,
                position_source="observed",
                life_state="alive",
                identity_status="assigned",
                observation_ids=[key],
                method="input_reconstruction",
            )
            if u == "subject":
                p["position"] = [30, 26]
                p.update(
                    position_source="prior_only",
                    identity_status="ambiguous",
                    observation_ids=[],
                    method="one_sided_visual_prior",
                )
                if kind == "shared":
                    p.update(
                        method="supported_shared_passage",
                        position_source="group_shared",
                        group_evidence_ids=[f"old-{i}" if conflict == "fresh" else "old"],
                    )
                if i == 16 or (kind == "shared" and i == 0):
                    p.update(
                        position=[x, 20],
                        position_source="observed",
                        method="input_reconstruction",
                        identity_status="assigned",
                        observation_ids=[key],
                    )
                if kind == "cut":
                    if i == 0:
                        p.update(break_before=True)
                    if i in (11, 13) and (i == 11 or conflict != "one_partial"):
                        p.update(
                            method="occluded_portrait", position_source="tracked", position=[x + 0.5, 20]
                        )
                if i == 5 and conflict == "protected":
                    p["provenance"] = {"human_confirmed": True}
            players.append(p)
        frames.append(
            dict(
                round_uid="r",
                video_ms=i * 100,
                players=players,
                view_valid=conflict != "cut_view" or i != 4,
            )
        )
        if i % 2 == 0:
            peer_id = players[1]["observation_ids"][0]
            group = [dict(id=peer_id, position=[x, 20], color="red")]
            if kind != "cut":
                group.append(dict(id=f"second-{i}", position=[x + 1, 20], color=None))
            if conflict == "occupied":
                group.append(dict(id=f"unclaimed-{i}", position=[30, 26], color=None))
            if conflict == "enemy":
                group.append(
                    dict(id=players[2]["observation_ids"][0], position=[x + 0.5, 19.5], color="teal")
                )
            rows.append(dict(video_ms=i * 100, detections=group))
    return dict(frames=frames, roster=roster), dict(frames=rows, team_colors={"red": "A", "teal": "B"})


@pytest.mark.parametrize(
    "kind,conflict",
    [
        ("opening", ""),
        ("shared", ""),
        ("cut", ""),
        ("opening", "enemy"),
        ("opening", "reused"),
        ("opening", "protected"),
        ("opening", "cut_view"),
        ("shared", "fresh"),
        ("shared", "enemy"),
        ("shared", "protected"),
        ("cut", "enemy"),
        ("cut", "one_partial"),
        ("cut", "occupied"),
        ("cut", "protected"),
    ],
)
def test_team_region_requires_fresh_compatible_video_evidence(kind, conflict):
    routes, centers = scene(kind, conflict)
    before = deepcopy(routes)
    source = dict(avatar_diameter_px=16, registration=dict(rect=[0, 0, 400, 400]))
    regions.apply(routes, source, centers)
    if conflict:
        assert routes == before
        return
    frames = routes["frames"]
    fixed = frames[6]["players"][0]
    assert fixed["position"][1] == 20 and fixed["method"] == "visible_team_region"
    assert fixed["identity_status"] == "ambiguous" and fixed["position_source"] == "prior_only"
    assert fixed["group_evidence_ids"] and not fixed["observation_ids"]
    assert all(f["players"][1:] == b["players"][1:] for f, b in zip(frames, before["frames"]))
    assert frames[-1]["players"][0] == before["frames"][-1]["players"][0]
    if kind == "cut":
        assert fixed["identity_candidates"] == ["peer", "subject"]
        assert frames[0]["players"][0]["break_before"]
        assert frames[11:] == before["frames"][11:]
    for previous, current in zip(frames, frames[1:]):
        if kind == "cut" and current["video_ms"] >= 1200:
            break
        assert math.dist(previous["players"][0]["position"], current["players"][0]["position"]) <= 1.81
    again = deepcopy(routes)
    regions.apply(routes, source, centers)
    assert routes == again
