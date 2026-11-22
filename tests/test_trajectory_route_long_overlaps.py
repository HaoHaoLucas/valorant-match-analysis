from copy import deepcopy

import pytest

from src.vod_enrichment import trajectory_route_long_overlaps as overlap


def scene():
    frames, samples = [], []
    roster = [{"player_uid": uid, "team_uid": "team"} for uid in ("subject", "peer")]
    for i in range(65):
        t = 100 * i
        root = i in (0, 1, 63, 64)
        subject = dict(
            player_uid="subject",
            life_state="alive",
            life_segment_id="same",
            position=[22 if root else 52, 30],
            position_source="observed" if root else "prior_only",
            identity_status="assigned" if root else "ambiguous",
            observation_ids=[f"s{i}"] if root else [],
        )
        peer = dict(
            player_uid="peer",
            life_state="alive",
            position=[22.5, 30],
            position_source="observed",
            identity_status="assigned",
            observation_ids=[f"p{i}"],
        )
        frames.append(dict(video_ms=t, view_valid=True, players=[subject, peer]))
        candidates = [
            (f"s{i}", "red", [22, 30]),
            (f"p{i}", "red", [22.5, 30]),
            (f"enemy{i}", "teal", [22.1, 30]),
        ]
        samples.append(
            dict(
                video_ms=t,
                detections=[
                    dict(id=k, color=c, position=xy) for k, c, xy in candidates
                ],
            )
        )
    raw = dict(frames=frames, roster=roster)
    return (
        raw,
        deepcopy(raw),
        dict(frames=samples, team_colors={"red": "team", "teal": "opponent"}),
    )


CONFIG = dict(registration=dict(rect=[0, 0, 400, 400]), avatar_diameter_px=16)


def test_long_overlap_preserves_sources_and_named_endpoints():
    raw, route, centers = scene()
    report = overlap.apply(route, raw, CONFIG, centers)
    assert [r["player_uid"] for r in report] == ["subject"]
    for i, (orig, after) in enumerate(zip(raw["frames"], route["frames"])):
        s = after["players"][0]
        assert after["players"][1] == orig["players"][1]
        if i in (0, 1, 63, 64):
            assert s == orig["players"][0]
        else:
            assert 22 <= s["position"][0] <= 22.5
            assert (s["identity_status"], s["position_source"]) == (
                "ambiguous",
                "prior_only",
            )
            assert s["identity_candidates"] == ["peer", "subject"]
            assert not s["observation_ids"]
            assert not any(z.startswith("enemy") for z in s["group_evidence_ids"])


@pytest.mark.parametrize(
    "reason", ["no_named_peer", "cut", "replay", "death", "teleport", "lost_samples"]
)
def test_insufficient_or_discontinuous_evidence_abstains(reason):
    raw, route, centers = scene()
    if reason == "no_named_peer":
        for f in route["frames"]:
            f["players"][1]["observation_ids"] = []
    elif reason == "cut":
        route["frames"][32].update(validity=dict(cut=True))
    elif reason == "replay":
        route["frames"][32].update(view_valid=False)
    elif reason == "death":
        route["frames"][32]["players"][0]["life_state"] = "dead"
    elif reason == "teleport":
        route["frames"][32]["players"][0]["verified_displacement"] = True
    else:
        del centers["frames"][24:34]
    before = deepcopy(route)
    assert overlap.apply(route, raw, CONFIG, centers) == []
    assert route == before


@pytest.mark.parametrize("protected", ["human", "group_shared", "tracked", "observed"])
def test_protected_center_survives(protected):
    raw, route, centers = scene()
    state = route["frames"][32]["players"][0]
    if protected == "human":
        state["provenance"] = {"human_confirmed": True}
    else:
        state["position_source"] = protected
    state["position"] = [22, 30]
    before = deepcopy(state)
    overlap.apply(route, raw, CONFIG, centers)
    assert state == before


def test_competing_widely_separated_paths_remain_unmodified():
    # Two alternatives can diverge and merge within the speed limit.
    layers = []
    ticks = list(range(0, 2100, 100))
    for i in range(len(ticks)):
        radius = min(i, 20 - i)
        layers.append(
            [
                ([30 + sign * radius, 30], f"{i}-{sign}", set())
                for sign in ((1, -1) if radius else (1,))
            ]
        )
    assert overlap._path(layers, ticks, 4) is None


def test_camera_reset_requires_a_jump_between_two_priors():
    frames = [
        dict(view_valid=True),
        dict(view_valid=False, validity=dict(cut=True)),
        dict(view_valid=True),
    ]
    states = [
        dict(position=[2, 3], position_source="prior_only"),
        dict(position=None),
        dict(position=[14, 4], position_source="prior_only"),
    ]
    assert overlap._prior_reset(frames, states, [0, 16, 33], 1, 4)
    assert not overlap._prior_reset(frames, states, [0, 150, 300], 1, 4)
    states[2]["position_source"] = "observed"
    assert not overlap._prior_reset(frames, states, [0, 16, 33], 1, 4)


def test_isolated_first_endpoint_cannot_change_an_ordinary_overlap():
    raw, route, centers = scene()
    for doc in (raw, route, centers):
        doc["frames"][0]["video_ms"] = -9100
    before = deepcopy(route)
    assert overlap.apply(route, raw, CONFIG, centers) == []
    assert route == before


@pytest.mark.parametrize(
    "reason", ["continuous", "few", "moved", "long", "replay", "invalid_neighbor"]
)
def test_single_registration_dropout_needs_same_scene(reason):
    points = [[10, 10], [40, 10], [70, 10], [10, 50], [70, 50]]
    players = [
        dict(
            player_uid=str(i),
            position=xy,
            position_source="observed",
            observation_ids=[str(i)],
            identity_status="assigned",
            life_state="alive",
        )
        for i, xy in enumerate(points)
    ]
    flags = dict(cut=False, layout_valid=False, registration_valid=False)
    frames = [
        dict(view_valid=True, players=players),
        dict(view_valid=False, players=[], validity=flags),
        dict(view_valid=True, players=deepcopy(players)),
    ]
    times = [0, 16, 33]
    if reason == "few":
        frames[2]["players"].pop()
    elif reason == "moved":
        frames[2]["players"][0]["position"] = [15, 10]
    elif reason == "long":
        times[-1] = 100
    elif reason == "replay":
        frames[1]["validity"]["broadcast_replay"] = True
    elif reason == "invalid_neighbor":
        frames[0]["view_valid"] = False
    assert overlap._continuous_cut(
        frames, times, 1, "subject", 4, allow_dropout=True
    ) == (reason == "continuous")
