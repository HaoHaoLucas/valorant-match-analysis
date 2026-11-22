from copy import deepcopy

import pytest

from src.vod_enrichment import trajectory_route_gallery_ownership as gallery


def scene():
    roster = [
        dict(player_uid=u, agent=a, team_uid=team)
        for u, a, team in [
            ("one", "omen", "A"),
            ("two", "omen", "B"),
            ("a", "viper", "A"),
            ("b", "neon", "B"),
            ("c", "jett", "A"),
        ]
    ]
    frames = []
    matches = []
    for i in range(41):
        states = []
        for j, p in enumerate(roster):
            uid = p["player_uid"]
            direct = i % 2 == 0 and (uid != "one" or i in (0, 40))
            xy = [[20, 25], [51 + i * 0.02, 50], [12, 65], [65, 70], [50, 15]][j]
            states.append(
                dict(
                    player_uid=uid,
                    life_state="alive",
                    life_segment_id="life",
                    position=xy if direct else None,
                    position_source="observed" if direct else None,
                    identity_status="assigned" if direct else "unassigned",
                    observation_ids=[f"{uid}-{i}"] if direct else [],
                )
            )
        frames.append(dict(video_ms=i * 100, view_valid=True, players=states))
        if i in (25, 27, 29, 31):
            matches.append(
                dict(
                    video_ms=i * 100,
                    matches={
                        "one": dict(position=[51 + i * 0.02, 50], exemplar=9),
                        "a": dict(position=[12, 65]),
                    },
                )
            )
    return dict(roster=roster, frames=frames), dict(frames=matches)


CFG = dict(registration=dict(rect=[0, 0, 400, 400]), avatar_diameter_px=16)


@pytest.mark.parametrize("camera_cut", [False, True])
def test_only_release_template_claim_on_repeated_exclusive_opponent(camera_cut):
    raw, e = scene()
    if camera_cut:
        raw["frames"][15].update(
            view_valid=False,
            validity=dict(cut=True, layout_valid=True, registration_valid=True),
        )
    cache = deepcopy(e)
    source = deepcopy(raw)
    filtered, report = gallery.filter_evidence(raw, CFG, e)
    assert raw == source and e == cache
    assert len(report) == 1 and report[0]["released_matches"] == 4
    assert all(
        row["matches"] == {"a": {"position": [12, 65]}} for row in filtered["frames"]
    )


@pytest.mark.parametrize(
    "condition",
    [
        "cut",
        "separate_agent",
        "ambiguous_owner",
        "close_own",
        "death",
        "single",
        "independent_observation",
    ],
)
def test_keep_gallery_without_contradictory_ownership(condition):
    raw, e = scene()
    if condition == "cut":
        raw["frames"][15].update(
            view_valid=False, validity=dict(cut=True, registration_valid=False)
        )
    if condition == "separate_agent":
        raw["roster"][1]["agent"] = "yoru"
    if condition == "ambiguous_owner":
        for f in raw["frames"]:
            f["players"][2]["observation_ids"] = f["players"][1]["observation_ids"]
    if condition == "close_own":
        raw["frames"][40]["players"][0]["position"] = [51, 50]
    if condition == "death":
        raw["frames"][16]["players"][0]["life_state"] = "dead"
    if condition == "single":
        e["frames"] = e["frames"][:1]
    if condition == "independent_observation":
        for row in e["frames"]:
            i = row["video_ms"] // 100
            raw["frames"][i]["players"][0].update(
                position=[51, 50],
                position_source="observed",
                identity_status="assigned",
                observation_ids=[f"direct-{i}"],
            )
    filtered, report = gallery.filter_evidence(raw, CFG, e)
    assert filtered is e and report == []


def test_moving_named_flanks_need_independent_readings_and_long_detour():
    own = ((100, [15, 10], "a"), (1000, [26, 10], "b"))
    assert not gallery._detour(own, list(own), [58, 30], 4)
    roots = [(0, [14, 10], "previous"), *own, (1100, [27, 10], "next")]
    assert gallery._detour(own, roots, [58, 30], 4)
    assert not gallery._detour(own, roots, [20, 13], 4)
    assert not gallery._detour(own, [(0, [2, 1], "bad"), *roots[1:]], [58, 30], 4)


def test_sparse_opponent_support_must_lie_on_the_measured_track():
    flank = ((0, [12, 20], "a"), (600, [15, 20], "b"))
    assert gallery._rival_match(flank, 100, [12.5, 20], 4) == "between"
    assert gallery._rival_match(flank, 100, [14, 22], 4) is None
    assert (
        gallery._rival_match((flank[0], (950, [15, 20], "late")), 100, [12.5, 20], 4)
        is None
    )
