"""Independent evidence, movement barriers and immutable native inputs."""

from copy import deepcopy

import pytest

from .occluded_return import proposals


def scene(returning=False):
    roster = [dict(player_uid=u, team_uid="home") for u in ("hidden", "peer", "other")]
    frames, ticks = [], []
    for i in range(48):
        stamp = dict(round_uid="match-r001", video_ms=i * 50, view_valid=True)
        players = []
        for u in ("hidden", "peer", "other"):
            players.append(
                dict(
                    player_uid=u,
                    life_state="alive",
                    position=[40, 50] if u == "other" else [20, 50],
                    observation_ids=[],
                    position_source="observed",
                )
            )
        uid = f"peer-{i}"
        players[1]["observation_ids"] = [uid]
        if i < 10 and not returning:
            players[0].update(
                method="v2_visible_team_group",
                position_source="group_shared",
                identity_candidates=["hidden", "peer"],
                observation_ids=[uid],
            )
        else:
            players[0].update(position=None, position_source=None)
        ds = [
            dict(
                detection_id=uid,
                visual_team_uid="home",
                detector_score=0.9,
                visual_identity_scores={"peer": 0.9},
                center_plot=[20, 50],
            )
        ]
        if returning and i >= 38:
            ds.append(
                dict(
                    detection_id=f"hidden-{i}",
                    visual_team_uid="home",
                    detector_score=0.7,
                    visual_identity_scores={"hidden": 0.5},
                    center_plot=[21, 50],
                )
            )
        frames.append(dict(stamp, players=players))
        ticks.append(dict(stamp, detections=ds))
    provenance = dict(media_sha256="media", matched_replay_positions_used=False)
    raw = dict(
        roster=roster,
        map_uid="match",
        frames=deepcopy(frames),
        observations=ticks,
        provenance=provenance,
    )
    route = dict(
        roster=roster,
        map_uid="match",
        frames=frames,
        provenance=dict(upstream=provenance),
    )
    return raw, route, dict(map_name="lotus", map_id="match", media_sha256="media")


@pytest.mark.parametrize("returning", [True, False])
def test_stationary_contact_without_overwriting_observations(returning):
    args = scene(returning)
    original = deepcopy(args)
    (w,) = proposals(*args)
    assert w["player_uid"] == "hidden" and w["guide"] == "peer"
    assert [p["video_ms"] for p in w["points"]] == list(
        range(0 if returning else 500, 1900 if returning else 2400, 50)
    )
    assert all(p["position"] == [20, 50] for p in w["points"])
    assert args == original


@pytest.mark.parametrize(
    "reason",
    [
        "teleport",
        "guide_teleport",
        "dead",
        "new_life",
        "human",
        "protected",
        "guide_moved",
        "second_guide",
        "guide_missing",
        "bad_observation",
        "unconfirmed",
        "team_only",
        "bind",
        "competing",
        "no_group",
        "exclusion",
        "too_long",
    ],
)
def test_reject_uncertain_coverage(reason):
    raw, route, source = scene()
    hidden, peer, other = route["frames"][20]["players"]
    if reason in ("teleport", "guide_teleport"):
        raw["possible_visual_relocations"] = [
            dict(
                player_uid="hidden" if reason == "teleport" else "peer",
                previous_video_ms=1500,
                video_ms=2500,
            )
        ]
    elif reason == "dead":
        raw["frames"][20]["players"][0]["life_state"] = "dead"
    elif reason == "new_life":
        hidden["life_segment_id"] = "a"
        route["frames"][28]["players"][0]["life_segment_id"] = "b"
    elif reason == "human":
        hidden["provenance"] = dict(human_confirmed=True)
    elif reason == "protected":
        peer["verified_displacement"] = True
    elif reason == "guide_moved":
        peer["position"] = [25, 50]
    elif reason == "second_guide":
        other["position"] = [21, 50]
    elif reason == "guide_missing":
        peer["position"] = None
    elif reason == "bad_observation":
        raw["observations"][20]["detections"][0]["suppressed_uids"] = ["peer"]
    elif reason == "unconfirmed":
        for tick in raw["observations"]:
            tick["detections"][0]["visual_identity_scores"] = {}
    elif reason == "team_only":
        raw["minimap_team_uid"] = "home"
    elif reason == "bind":
        source["map_name"] = "Bind"
    elif reason == "competing":
        raw["observations"][24]["detections"].append(
            dict(
                detection_id="spare",
                visual_team_uid="home",
                detector_score=0.9,
                visual_identity_scores={"hidden": 0.95},
                center_plot=[40, 60],
            )
        )
    elif reason == "no_group":
        route["frames"][9]["players"][0]["identity_candidates"] = ["hidden"]
    elif reason == "exclusion":
        raw["observations"][8]["detections"][0]["suppressed_uids"] = ["hidden"]
    elif reason == "too_long":
        for seq in (raw["frames"], route["frames"], raw["observations"]):
            for f in seq:
                f["video_ms"] *= 5
    assert not proposals(raw, route, source)


@pytest.mark.parametrize("reason", ["cut", "broadcast_replay"])
def test_no_evidence_across_cuts_or_replay(reason):
    raw, route, source = scene()
    for seq in (raw["frames"], route["frames"], raw["observations"]):
        seq[35]["validity"] = {reason: True}
    (w,) = proposals(raw, route, source)
    assert w["end_ms"] < 1750


def test_isolated_dropout_splits_output_and_checks_stationarity():
    raw, route, source = scene()
    for seq in (raw["frames"], route["frames"], raw["observations"]):
        seq[25]["view_valid"] = False
    a, b = proposals(raw, route, source)
    assert (a["end_ms"], b["start_ms"]) == (1200, 1300)
    route["frames"][26]["players"][1]["position"] = [21, 50]
    assert not proposals(raw, route, source)


@pytest.mark.parametrize("flag", ["suppressed_uids", "pov_uids", "shared_uids"])
def test_return_must_be_eligible(flag):
    raw, route, source = scene(True)
    for tick in raw["observations"][38:]:
        tick["detections"][-1][flag] = (
            ["hidden"] if flag == "suppressed_uids" else ["peer"]
        )
    assert not proposals(raw, route, source)
