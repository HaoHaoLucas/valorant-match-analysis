"""A competing portrait path needs independent native evidence and no jumps."""

from copy import deepcopy

import numpy as np
import pytest

from src.vod_enrichment.trajectory_route_surface import Surface

from . import portrait_prior


@pytest.fixture(autouse=True)
def _map(monkeypatch):
    alpha = np.full((201, 201), 255, dtype=np.uint8)
    alpha[:, :12] = 0
    monkeypatch.setattr(portrait_prior, "load", lambda *args: Surface(alpha))


def _box(oid, xy, u, team="A", score=0.95):
    return dict(
        detection_id=oid,
        center_plot=xy,
        visual_team_uid=team,
        detector_score=0.9,
        visual_identity_scores={u: score},
    )


def _reading(u, d):
    return dict(
        player_uid=u,
        life_state="alive",
        position=d["center_plot"],
        observation_ids=[d["detection_id"]],
        method="v2_track_assignment",
        identity_status="assigned",
        position_source="observed",
    )


def _scene(future):
    roster = [
        dict(player_uid="p", team_uid="A", agent="phoenix"),
        dict(player_uid="g", team_uid="A", agent="harbor"),
        dict(player_uid="h", team_uid="B", agent="omen"),
    ]
    frames, ticks, originals = [], [], []
    for i in range(29):
        stamp = dict(video_ms=i * 100, view_valid=future or i < 28, round_uid="round")
        xy = [25 + i / 2, 35]
        target = _box(f"p{i}", xy, "p")
        guide = _box(f"g{i}", [xy[0], 37], "g")
        enemy = _box(f"h{i}", [75, 57], "h", "B")
        detections = [target, guide, enemy]
        p = _reading("p", target)
        native = deepcopy(p)
        if future and i < 24 or not future and i > 0:
            if future or i != 20:
                native = dict(
                    player_uid="p",
                    life_state="alive",
                    position=None,
                    observation_ids=[],
                )
            if i == 0:
                p = dict(
                    player_uid="p",
                    life_state="alive",
                    method="expired_observer_prior",
                    position=None,
                    observation_ids=[],
                )
            elif i < 24:
                p.update(
                    position=[37 if future else 25, 35],
                    position_source="prior_only",
                    identity_status="ambiguous",
                    method="v2_last_or_next_location",
                    observation_ids=[],
                    break_before=future and i == 1,
                )
            else:
                target["visual_identity_scores"] = {}
                marker = _box(f"marker-{i}", [2, 2], "h", "B")
                marker["detector_score"] = 0.4
                detections.append(marker)
                p = _reading("p", marker)
                if i == 24:
                    p.update(
                        break_before=True,
                        boundary_reason="unsupported_prior_reacquisition",
                    )
        players = [p, _reading("g", guide), _reading("h", enemy)]
        frames.append(dict(stamp, players=players))
        originals.append(dict(stamp, players=[native, *deepcopy(players[1:])]))
        ticks.append(dict(stamp, detections=detections))
    origin = dict(matched_replay_positions_used=False, media_sha256="media")
    raw = dict(
        roster=roster,
        map_uid="map",
        frames=originals,
        observations=ticks,
        provenance=origin,
    )
    route = dict(
        roster=roster, map_uid="map", frames=frames, provenance=dict(upstream=origin)
    )
    return raw, route, dict(map_name="lotus", map_id="map", media_sha256="media")


@pytest.mark.parametrize("future", [True, False])
def test_correct_only_the_prior_and_unreachable_decoy(future):
    args = _scene(future)
    before = deepcopy(args)
    (w,) = portrait_prior.proposals(*args)
    assert args == before
    assert w["guide"] == "g"
    assert w["reason"] == ("future_free_track" if future else "stale_decoy_track")
    expected = [
        dict(video_ms=i * 100, position=[25 + i / 2, 35])
        for i in range(1, 24 if future else 28)
    ]
    if future:
        expected[0]["break_before"] = True
    assert expected == w["points"]


@pytest.mark.parametrize("future", [False, True])
@pytest.mark.parametrize(
    "fault",
    [
        "partial",
        "bind",
        "cut",
        "native_cut",
        "tick_cut",
        "protected",
        "protected_native",
        "relocated",
        "occluded",
        "missing",
        "guide_lost",
        "ambiguous_guide",
        "guide_cut",
        "pov",
        "suppressed",
        "claimed",
        "unowned",
        "shared",
        "tie",
        "distant",
        "duplicate",
        "anchor",
        "raw_anchor",
        "late_death",
        "prior_changed",
        "strong_alt",
        "too_sparse",
        "tail_cut",
    ],
)
def test_candidate_needs_exclusive_continuous_evidence(future, fault):
    raw, route, source = _scene(future)
    fs = route["frames"]
    original = raw["frames"]
    ticks = raw["observations"]
    target = ticks[12]["detections"][0]
    endpoint = 24 if future else 0
    if fault == "partial":
        raw["minimap_team_uid"] = "A"
    elif fault == "bind":
        source["map_name"] = "bind"
    elif fault == "cut":
        fs[8]["cut"] = True
    elif fault == "native_cut":
        original[9]["view_valid"] = False
    elif fault == "tick_cut":
        ticks[7]["cut"] = True
    elif fault == "protected":
        fs[14]["players"][0]["verified_displacement"] = True
    elif fault == "protected_native":
        original[13]["players"][1]["verified_displacement"] = True
    elif fault == "relocated":
        raw["possible_visual_relocations"] = [
            dict(player_uid="p", video_ms=3300, previous_video_ms=1800)
        ]
    elif fault == "occluded":
        original[8]["players"][0]["method"] = "native_teleport_occluded"
    elif fault == "missing":
        original[11]["players"].pop(0)
    elif fault == "guide_lost":
        for i in range(8, 16):
            ticks[i]["detections"][1]["suppressed_uids"] = ["g"]
    elif fault == "ambiguous_guide":
        raw["roster"][2]["team_uid"] = "A"
        for i, t in enumerate(ticks):
            d = t["detections"][2]
            d.update(visual_team_uid="A", center_plot=t["detections"][1]["center_plot"])
            fs[i]["players"][2]["position"] = d["center_plot"]
    elif fault == "guide_cut":
        fs[13]["players"][1]["break_before"] = True
    elif fault == "pov":
        target["named_pov_evidence"] = {"player_uid": "p"}
    elif fault == "suppressed":
        target["suppressed_uids"] = ["p"]
    elif fault == "claimed":
        for i in range(5, 18):
            original[i]["players"][1]["observation_ids"] = [f"p{i}"]
    elif fault == "unowned":
        original[13]["players"][0].update(position=[44, 44], observation_ids=["fake"])
    elif fault == "shared":
        target["shared_uids"] = ["p", "g"]
    elif fault == "tie":
        ticks[12]["detections"].append(dict(target, detection_id="competing"))
    elif fault == "distant":
        target["center_plot"] = [79, 56]
    elif fault == "duplicate":
        target["detection_id"] = "p11"
    elif fault == "anchor":
        ticks[endpoint]["detections"][0]["visual_identity_scores"] = {"p": 0.3}
    elif fault == "raw_anchor":
        original[endpoint]["players"][2]["observation_ids"] = [f"p{endpoint}"]
    elif fault == "late_death":
        original[25]["players"][0]["life_state"] = "dead"
    elif fault == "prior_changed":
        fs[15]["players"][0]["position"] = [60, 60]
    elif fault == "strong_alt":
        ticks[12]["detections"].append(
            dict(target, detection_id="alternative", visual_team_uid=None)
        )
    elif fault == "too_sparse":
        for i in range(6, 17):
            ticks[i]["detections"].pop(0)
    elif fault == "tail_cut":
        fs[25]["cut"] = True
    assert not portrait_prior.proposals(raw, route, source)


@pytest.mark.parametrize(
    "fault",
    [
        "no_jump",
        "native_missing",
        "native_denied",
        "wrong_native",
        "on_map",
        "team",
        "strong",
        "static_moved",
        "competing_tail",
        "tail_no_boxes",
        "no_end",
    ],
)
def test_stale_prior_requires_an_impossible_suffix_and_positive_alternative(fault):
    raw, route, source = _scene(False)
    fs = route["frames"]
    ticks = raw["observations"]
    native = raw["frames"][20]["players"][0]
    if fault == "no_jump":
        fs[24]["players"][0].pop("boundary_reason")
    elif fault == "native_missing":
        native.update(position=None, observation_ids=[], identity_status="unassigned")
    elif fault == "native_denied":
        ticks[20]["detections"][0]["suppressed_uids"] = ["p"]
    elif fault == "wrong_native":
        native["observation_ids"] = ["g20"]
    elif fault == "on_map":
        for i in range(24, 28):
            fs[i]["players"][0]["position"] = ticks[i]["detections"][-1][
                "center_plot"
            ] = [75, 75]
    elif fault == "team":
        ticks[25]["detections"][-1]["visual_team_uid"] = "A"
    elif fault == "strong":
        ticks[24]["detections"][-1]["detector_score"] = 0.95
    elif fault == "static_moved":
        fs[26]["players"][0]["position"] = ticks[26]["detections"][-1][
            "center_plot"
        ] = [2, 7]
    elif fault == "competing_tail":
        ticks[25]["detections"].append(
            dict(ticks[25]["detections"][0], detection_id="competitor")
        )
    elif fault == "tail_no_boxes":
        for i in range(24, 28):
            ticks[i]["detections"].pop(0)
    elif fault == "no_end":
        fs[28]["view_valid"] = True
    assert not portrait_prior.proposals(raw, route, source)


@pytest.mark.parametrize(
    "fault",
    [
        "not_expired",
        "break",
        "missing_first",
        "inadequate_tail",
        "unconfirmed",
        "break_after",
        "anchor_protected",
    ],
)
def test_future_prior_requires_support_at_both_ends(fault):
    raw, route, source = _scene(True)
    fs = route["frames"]
    ticks = raw["observations"]
    if fault == "not_expired":
        fs[0]["players"][0]["method"] = "unsupported_identity_prior"
    elif fault == "break":
        fs[1]["players"][0]["break_before"] = False
    elif fault == "missing_first":
        ticks[0]["detections"].pop(0)
    elif fault == "inadequate_tail":
        for i in range(21, 24):
            ticks[i]["detections"].pop(0)
    elif fault == "unconfirmed":
        for i in range(25, 29):
            ticks[i]["detections"][0]["visual_identity_scores"] = {"p": 0.2}
    elif fault == "break_after":
        fs[26]["players"][0]["break_before"] = True
    elif fault == "anchor_protected":
        raw["frames"][26]["players"][0]["verified_displacement"] = True
    assert not portrait_prior.proposals(raw, route, source)
