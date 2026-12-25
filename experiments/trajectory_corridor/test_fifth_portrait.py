"""A spare box is useful only when the rest of the team is accounted for."""

from copy import deepcopy
import numpy as np
import pytest

from src.vod_enrichment.trajectory_route_surface import Surface
from . import fifth_portrait as rule


def scene(monkeypatch):
    white = Surface(np.full((201, 201), 255, np.uint8))
    monkeypatch.setattr(rule, "load", lambda *_: white)
    roster = [
        dict(player_uid=q, team_uid="home", agent=agent)
        for q, agent in zip("pabcd", ("waylay", "sage", "skye", "omen", "cypher"))
    ]
    frames, ticks = [], []
    for i in range(18):
        meta = dict(round_uid="r", video_ms=80 * i, view_valid=True)
        row = []
        detections = []
        for j, q in enumerate("pabcd"):
            xy = [10 + 6 * j, 30]
            oid = f"{q}-{i}"
            pl = dict(
                player_uid=q,
                life_state="unknown",
                position=xy,
                method="v2_track_assignment",
                position_source="observed",
                observation_ids=[oid],
                identity_status="assigned",
            )
            if j == 0:
                pl.update(
                    position=None,
                    position_source=None,
                    identity_status="unassigned",
                    method="expired_observer_prior",
                    observation_ids=[],
                    rejected_prior_id="previous",
                    break_before=True,
                )
                if i == 0:
                    pl.update(
                        position=[10, 29],
                        position_source="prior_only",
                        method="v2_last_or_next_location",
                        support_ids=["previous"],
                    )
            row.append(pl)
            detections.append(
                dict(
                    detection_id=oid,
                    center_plot=xy,
                    visual_team_uid="home",
                    visual_identity_scores={q: 0.08 if j == 0 else 0.95},
                    detector_score=0.94,
                )
            )
        frames.append(dict(meta, players=row))
        ticks.append(dict(meta, detections=detections))
    provenance = dict(media_sha256="sha", matched_replay_positions_used=False)
    raw = dict(
        roster=roster,
        map_uid="m",
        frames=deepcopy(frames),
        observations=ticks,
        provenance=provenance,
    )
    route = dict(
        roster=roster, map_uid="m", frames=frames, provenance=dict(upstream=provenance)
    )
    return raw, route, dict(map_name="lotus", map_id="m", media_sha256="sha")


def test_distinct_fifth_vote_only_inside_the_observed_interval(monkeypatch):
    args = scene(monkeypatch)
    raw, route, _ = args
    raw["observations"] = [
        t for t in raw["observations"] if 160 <= t["video_ms"] <= 1200
    ]
    old = deepcopy(args)
    (window,) = rule.proposals(*args)
    assert args == old
    assert window["measured_ticks"] == 14
    points = window["points"]
    assert [p["video_ms"] for p in points] == list(range(160, 1201, 80))
    assert all(p["position"] == [10, 30] for p in points)
    assert [p["video_ms"] for p in points if p.get("break_before")] == [160]


@pytest.mark.parametrize(
    "fault",
    [
        "sparse",
        "prior",
        "owner",
        "raw_owner",
        "overlap",
        "other_team",
        "decoy",
        "too_far",
        "duplicate",
        "no_vote",
        "one_teammate_missing",
        "ambiguous",
        "suppressed",
        "shared",
        "pov",
        "raw_life",
        "review",
        "life",
        "relocation",
        "layout",
        "cut",
        "invalid_tick",
        "other_map",
        "camera",
        "no_surface",
        "different_source",
        "raw_anchor",
        "movement",
        "drift",
        "unbroken_exit",
    ],
)
def test_reject_unsupported_fifth_center(monkeypatch, fault):
    raw, route, source = scene(monkeypatch)
    fs = route["frames"]
    orig = raw["frames"]
    ticks = raw["observations"]
    ds = ticks[8]["detections"]
    if fault == "sparse":
        raw["observations"] = ticks[::2]
    elif fault == "prior":
        fs[0]["players"][0]["position"] = [50, 40]
    elif fault == "owner":
        fs[8]["players"][1]["observation_ids"] = ["p-8"]
    elif fault == "raw_owner":
        orig[8]["players"][1]["observation_ids"] = ["p-8"]
    elif fault == "overlap":
        ds[0]["center_plot"] = [16, 30]
    elif fault == "other_team":
        ds[0]["visual_team_uid"] = "away"
    elif fault == "decoy":
        ds.append(dict(ds[0], detection_id="other"))
    elif fault == "too_far":
        ds[0]["center_plot"] = [40, 50]
    elif fault == "duplicate":
        ds[0]["detection_id"] = "p-9"
    elif fault == "no_vote":
        for t in ticks:
            t["detections"][0]["visual_identity_scores"] = {}
    elif fault == "one_teammate_missing":
        ds[1]["visual_identity_scores"] = {}
    elif fault == "ambiguous":
        ds[0]["visual_identity_scores"] = {"b": 0.55}
    elif fault == "suppressed":
        ds[0]["suppressed_uids"] = ["p"]
    elif fault == "shared":
        ds[0]["shared_uids"] = ["p", "a"]
    elif fault == "pov":
        ds[0]["named_pov_evidence"] = {"player_uid": "p"}
    elif fault == "raw_life":
        orig[8]["players"][0]["life_state"] = "dead"
    elif fault == "review":
        fs[8]["players"][3]["provenance"] = {"human_confirmed": True}
    elif fault == "life":
        fs[8]["players"][2]["life_state"] = "dead"
    elif fault == "relocation":
        raw["possible_visual_relocations"] = [
            dict(player_uid="p", previous_video_ms=600, video_ms=2100)
        ]
    elif fault == "layout":
        fs[8]["view_valid"] = False
    elif fault == "cut":
        orig[8]["validity"] = {"cut": True}
    elif fault == "invalid_tick":
        ticks[8]["broadcast_replay"] = True
    elif fault == "other_map":
        source["map_name"] = "BIND"
    elif fault == "camera":
        raw["minimap_team_uid"] = "home"
    elif fault == "no_surface":
        monkeypatch.setattr(rule, "load", lambda *_: None)
    elif fault == "different_source":
        fs[8]["players"][0]["rejected_prior_id"] = "other"
    elif fault == "raw_anchor":
        orig[8]["players"][0]["position"] = [10, 30]
    elif fault == "movement":
        orig[8]["players"][2]["method"] = "native_teleport_occluded"
    elif fault == "drift":
        ds[0]["center_plot"] = [11.5, 30]
    elif fault == "unbroken_exit":
        fs[-1]["players"][0].update(
            position=[75, 40], break_before=False, method="v2_track_assignment"
        )
    assert not rule.proposals(raw, route, source)


@pytest.mark.parametrize(
    "start,end,expected",
    [(1, 9, (10, 17)), (11, 17, (1, 10)), (4, 10, None), (1, 17, None), (2, 4, None)],
)
def test_overlap_can_confirm_a_single_adjacent_flank(monkeypatch, start, end, expected):
    args = scene(monkeypatch)
    old = dict(
        reason="weak_portrait_track",
        player_uid="p",
        points=[
            dict(video_ms=i * 80, position=[10.1, 30]) for i in range(start, end + 1)
        ],
    )
    before = deepcopy(old)
    ws = rule.proposals(*args, previous=dict(accepted=[old], conflicts=[]))
    assert old == before
    if expected is None:
        assert not ws
        return
    (w,) = ws
    a, b = expected
    assert w["reason"] == "corroborated_portrait_extension"
    assert w["start_ms"] == a * 80 and w["end_ms"] == b * 80
    assert [p["video_ms"] for p in w["points"]] == list(range(a * 80, b * 80 + 1, 80))
    assert bool(w["points"][0].get("break_before")) == (a == 1)


@pytest.mark.parametrize(
    "problem", ["unrelated", "gap", "position", "speed", "break", "two"]
)
def test_ambiguous_or_disconnected_neighbour_abstains(monkeypatch, problem):
    args = scene(monkeypatch)
    prior = [
        dict(
            reason="weak_portrait_track",
            player_uid="p",
            points=[dict(video_ms=i * 80, position=[10, 30]) for i in range(1, 9)],
        )
    ]
    p = prior[0]
    if problem == "unrelated":
        p["reason"] = "overlapping_teammate"
    elif problem == "gap":
        p["points"].pop(4)
    elif problem == "position":
        p["points"][3]["position"] = [11, 30]
    elif problem == "speed":
        p["points"][-1]["position"] = [10.48, 30]
        for grid in (args[0]["frames"], args[1]["frames"], args[0]["observations"]):
            grid[9]["video_ms"] = 685
    elif problem == "break":
        p["points"][4]["break_before"] = True
    else:
        prior.append(deepcopy(p))
    assert not rule.proposals(*args, previous=dict(accepted=prior, conflicts=[]))


def test_rejected_weak_estimate_cannot_anchor_an_extension(monkeypatch):
    args = scene(monkeypatch)
    weak = dict(
        reason="weak_portrait_track",
        player_uid="p",
        points=[dict(video_ms=i * 80, position=[10.1, 30]) for i in range(1, 10)],
    )
    prior = dict(
        rule="mirror_path_evidence",
        player_uid="p",
        points=[dict(video_ms=720, position=[70, 15])],
    )
    for kept in ([prior], []):
        assert not rule.proposals(*args, previous=dict(accepted=kept, conflicts=[weak]))


def test_no_jump_to_immediately_adjacent_accepted_position(monkeypatch):
    args = scene(monkeypatch)
    for grid in (args[0]["frames"], args[1]["frames"], args[0]["observations"]):
        for i, t in enumerate(grid):
            t["video_ms"] = i * 100
    for i, t in enumerate(args[0]["observations"]):
        if i < 13:
            t["detections"][0]["visual_identity_scores"]["p"] = 0.035
        else:
            t["detections"][0]["center_plot"] = [70, 15]
    prior = dict(
        player_uid="p",
        reason="weak_portrait_track",
        points=[dict(video_ms=i * 100, position=[70, 15]) for i in range(13, 18)],
    )
    previous = dict(accepted=[prior], conflicts=[])
    assert not rule.proposals(*args, previous=previous)
    prior["points"][0]["break_before"] = True
    assert rule.proposals(*args, previous=previous)[0]["end_ms"] == 1200
