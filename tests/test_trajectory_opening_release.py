"""Opening estimates must be ambiguous, non-owning and confined to a single life."""

from copy import deepcopy

import pytest

from src.vod_enrichment.trajectory_opening_release import repair
from test_trajectory_sustained import Floor


def _scene(mode="single"):
    players = ["target", "peer", "second", "other", "rival"]
    roster = [
        dict(
            player_uid=u,
            team_uid="B" if u == "rival" else "A",
            agent="same" if u in ("target", "rival") else u,
        )
        for u in players
    ]
    meta = dict(
        map_uid="m", asset_id="v", coordinate_space="plot_percent", roster=roster
    )
    frames, obs = [], []
    for i in range(90):
        boxes = []
        states = []
        x = 20 + i * 0.22

        def add(u, xy, team, score=0.96):
            oid = f"{u}-{i}"
            boxes.append(
                dict(
                    detection_id=oid,
                    center_plot=xy,
                    visual_team_uid=team,
                    detector_score=0.95,
                    visual_identity_scores={u: score},
                )
            )
            return oid

        for entry in roster:
            u = entry["player_uid"]
            pos = {
                "peer": [x, 20],
                "target": [x, 21],
                "second": [x, 22],
                "other": [x, 21.5],
                "rival": [70, 70],
            }[u]
            p = dict(
                player_uid=u,
                life_state="alive",
                life_segment_id=1,
                position_source="observed",
                method="v2_track_assignment",
                observation_ids=[],
                position=pos,
                identity_status="assigned",
            )
            if mode == "mirror" and u == "target" and i < 20:
                if i < 2:
                    p.update(
                        position=[70, 70],
                        position_source="tracked",
                        observation_ids=[add(u, [70, 70], None, 0.65)],
                    )
                else:
                    p.update(
                        position=[45, 45],
                        method="v2_bracket",
                        position_source="interpolated",
                        identity_status="ambiguous",
                        support_ids=["target-1", "target-20"],
                    )
            elif (
                mode != "mirror"
                and i < 80
                and (u == "target" or (u == "other" and mode == "pair"))
            ):
                p.update(
                    position=None,
                    position_source=None,
                    identity_status="unassigned",
                    break_before=True,
                    method="expired_observer_prior",
                )
            elif u == "second" and mode == "pair" and i % 2:
                p.update(position_source="interpolated", method="v2_bracket")
            else:
                if u in ("other", "second") and mode != "pair":
                    p["position"] = [55, 58]
                p["observation_ids"] = [add(u, p["position"], entry["team_uid"])]
            states.append(p)
        if mode != "pair":
            add("witness", [x, 21.5], "A", 0.1)
        frames.append(
            dict(video_ms=i * 100, players=states, view_valid=True, round_uid="m-r001")
        )
        obs.append(dict(video_ms=i * 100, detections=boxes, view_valid=True))
    raw = dict(
        **meta,
        frames=deepcopy(frames),
        observations=obs,
        avatar_diameter_px=18,
        provenance=dict(media_sha256="h"),
    )
    for f in raw["frames"]:
        for p in f["players"]:
            p.pop("break_before", None)
    routes = dict(**meta, frames=frames, provenance=dict(upstream=raw["provenance"]))
    source = dict(
        map_id="m",
        media_sha256="h",
        avatar_diameter_px=18,
        roster=roster,
        registration=dict(rect=[0, 0, 400, 400]),
    )
    return raw, routes, source


@pytest.mark.parametrize("mode,count", [("single", 80), ("pair", 160), ("mirror", 20)])
def test_release_preserves_ownership_and_boundaries(mode, count):
    raw, d, src = _scene(mode)
    frozen, before = deepcopy((raw, d))
    result = repair(raw, d, src, surface=Floor())
    assert result["applied_cells"] == count
    assert frozen == raw
    for old, new in zip(before["frames"], d["frames"], strict=True):
        for a, b in zip(old["players"], new["players"], strict=True):
            if a == b:
                continue
            assert b["player_uid"] in ("target", "other")
            assert b["identity_status"] == "ambiguous"
            assert not b["observation_ids"] and b["support_ids"]
            for key in ("life_state", "life_segment_id", "break_before"):
                assert a.get(key) == b.get(key)
    assert not repair(raw, d, src, surface=Floor())["applied_cells"]


@pytest.mark.parametrize("mode", ["single", "pair", "mirror"])
@pytest.mark.parametrize(
    "flag", ["cut", "death", "human", "region", "displacement", "raw", "segment"]
)
def test_never_cross_protected_evidence(mode, flag):
    raw, d, src = _scene(mode)
    f = d["frames"][8]
    p = f["players"][0]
    if flag == "cut":
        f["cut"] = True
    elif flag == "death":
        p["life_state"] = "dead"
    elif flag == "human":
        p["provenance"] = dict(human_confirmed=True)
    elif flag == "region":
        p["position_region"] = dict(method="manual")
    elif flag == "displacement":
        p["verified_displacement"] = True
    elif flag == "raw":
        raw["frames"][8]["players"][0]["break_before"] = True
    elif flag == "segment":
        p["life_segment_id"] = 2
    before = deepcopy(d)
    repair(raw, d, src, surface=Floor())
    assert [x["players"][0] for x in d["frames"]] == [
        x["players"][0] for x in before["frames"]
    ]


@pytest.mark.parametrize("flag", ["strong", "colour", "rival", "witness", "separation"])
def test_unconfirmed_mirror_is_left_alone(flag):
    raw, d, src = _scene("mirror")
    box = raw["observations"][0]["detections"][0]
    if flag == "strong":
        box["visual_identity_scores"]["target"] = 0.92
    if flag == "colour":
        box["visual_team_uid"] = "A"
    if flag == "rival":
        d["roster"][-1]["agent"] = "another"
    if flag == "witness":
        for tick in raw["observations"]:
            tick["detections"].pop()
    if flag == "separation":
        d["frames"][20]["players"][0]["position"] = [60, 60]
    assert repair(raw, d, src, surface=Floor())["applied_cells"] == 0


def _split():
    from test_trajectory_opening_group import _round

    raw, d, src = _round(False)
    shared = d["frames"][10]["players"][0]
    shared.update(
        position_source="group_shared",
        identity_status="ambiguous",
        observation_ids=["peer-10"],
        support_ids=["target-9"],
    )
    for f in d["frames"][11:70]:
        f["players"][0]["support_ids"] = ["target-9", "target-70"]
    d["frames"][11]["players"][0]["break_before"] = True
    return raw, d, src


def test_split_keeps_the_left_contact_and_its_own_tracker_break():
    raw, d, src = _split()
    before = deepcopy(d)
    assert repair(raw, d, src, surface=Floor())["applied_cells"] == 59
    assert before["frames"][:11] == d["frames"][:11]
    assert before["frames"][70:] == d["frames"][70:]
    assert d["frames"][11]["players"][0]["break_before"]
    assert d["frames"][40]["players"][0]["position"][1] > 40


@pytest.mark.parametrize("flag", ["anchor", "cut", "support", "peer", "human", "break"])
def test_split_requires_one_continuous_pair_of_endpoints(flag):
    raw, d, src = _split()
    fs = d["frames"]
    if flag == "anchor":
        fs[10]["players"][0]["support_ids"] = ["target-5"]
    if flag == "cut":
        fs[10]["cut"] = True
    if flag == "support":
        fs[15]["players"][0]["support_ids"] = ["target-8", "target-70"]
    if flag == "peer":
        for i in (9, 70):
            fs[i]["players"][2]["position"] = fs[i]["players"][1]["position"]
    if flag == "human":
        fs[40]["players"][0]["provenance"] = {"human_confirmed": True}
    if flag == "break":
        fs[40]["players"][0]["break_before"] = True
    before = deepcopy(d)
    assert not repair(raw, d, src, surface=Floor())["applied_cells"]
    assert d == before


@pytest.mark.parametrize("flag", ["missing", "weak", "rival", "early", "alone", "jump"])
def test_opening_needs_repeated_contact_and_a_unique_return(flag):
    raw, d, src = _scene("pair" if flag in ("alone", "jump") else "single")
    if flag == "missing":
        for f in raw["observations"]:
            f["detections"].pop()
    if flag == "weak":
        for f in raw["observations"][80:]:
            f["detections"][0]["detector_score"] = 0.1
    if flag == "rival":
        for f in raw["observations"]:
            f["detections"][-1]["visual_team_uid"] = "B"
    if flag == "early":
        d["frames"][0]["players"][0]["method"] = "unknown"
    if flag == "alone":
        d["frames"][0]["players"][3]["method"] = "unknown"
    if flag == "jump":
        d["frames"][21]["players"][2]["position"] = [80, 80]
    assert not repair(raw, d, src, surface=Floor())["applied_cells"]


def test_position_region_is_checked_but_never_converted_to_a_point():
    raw, d, src = _scene()
    p = d["frames"][12]["players"][0]
    p["position_region"] = dict(
        player_uid="target",
        method="named_hud_and_minimap_spike",
        center=[23, 20],
        radius_percent=4,
    )
    before = deepcopy(p)
    assert repair(raw, d, src, surface=Floor())["applied_cells"] == 79
    assert d["frames"][12]["players"][0] == before


def test_release_must_not_borrow_support_from_a_later_tracker_life():
    raw, routes, source = _scene()
    frames = routes["frames"]
    frames[80]["players"][0]["position_source"] = "tracked"
    for frame in frames[81:]:
        frame["players"][0]["life_segment_id"] = 2
    before = deepcopy(routes)
    assert not repair(raw, routes, source, surface=Floor())["applied_cells"]
    assert routes == before
