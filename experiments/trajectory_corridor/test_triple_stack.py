"""Only estimate a stationary group with two independently supported absences."""

from copy import deepcopy

import numpy as np
import pytest

from src.vod_enrichment.trajectory_route_surface import Surface

from . import triple_stack as rule


@pytest.fixture
def surface(monkeypatch):
    surface = Surface(np.full((201, 201), 255, dtype=np.uint8))
    monkeypatch.setattr(rule, "load", lambda *_: surface)
    return surface


def _scene():
    roster = [
        dict(player_uid=u, team_uid="t", agent=a)
        for u, a in zip("abgxy", ("cypher", "viper", "sova", "neon", "sage"))
    ]
    positions = {
        "a": [20, 30],
        "b": [20, 29],
        "g": [20, 31],
        "x": [10, 20],
        "y": [40, 60],
    }
    frames, originals, ticks = [], [], []
    for i in range(164):
        stamp = dict(video_ms=50 * i, round_uid="round", view_valid=True)
        players, native, ds = [], [], []
        for u in positions:
            xy = positions[u]
            p = dict(
                player_uid=u,
                life_state="alive",
                position=None,
                identity_status="unassigned",
                observation_ids=[],
            )
            if u == "a" and 4 <= i <= 160 or u == "b" and 14 <= i <= 160:
                native.append(deepcopy(p))
                start = 30 if u == "a" else 44
                if i < start:
                    p.update(
                        position_source="prior_only",
                        position=list(xy),
                        identity_status="ambiguous",
                        method="v2_last_or_next_location",
                    )
                else:
                    p.update(method="expired_observer_prior", break_before=True)
            else:
                oid = f"{u}-{i}"
                p.update(
                    position_source="observed",
                    position=list(xy),
                    identity_status="assigned",
                    method="v2_track_assignment",
                    observation_ids=[oid],
                )
                ds.append(
                    dict(
                        detection_id=oid,
                        center_plot=list(xy),
                        visual_team_uid="t",
                        detector_score=0.95,
                        visual_identity_scores={u: 0.98},
                    )
                )
                native.append(deepcopy(p))
            players.append(p)
        if 14 <= i <= 27:
            winner = "a" if i <= 20 else "b"
            ds.append(
                dict(
                    detection_id=f"free-{i}",
                    center_plot=[20, 29.5],
                    visual_team_uid="t",
                    detector_score=0.81,
                    visual_identity_scores={winner: 0.15, "g": 0.04},
                )
            )
        frames.append(dict(stamp, players=players))
        originals.append(dict(stamp, players=native))
        ticks.append(dict(stamp, detections=ds))
    provenance = dict(matched_replay_positions_used=False, media_sha256="sha")
    raw = dict(
        map_uid="m",
        roster=roster,
        frames=originals,
        observations=ticks,
        provenance=provenance,
    )
    route = dict(
        map_uid="m", roster=roster, frames=frames, provenance=dict(upstream=provenance)
    )
    return raw, route, dict(map_id="m", map_name="lotus", media_sha256="sha")


def _drop(raw, route, i):
    for stream in (raw["frames"], route["frames"], raw["observations"]):
        stream[i].update(view_valid=False, validity=dict(layout_valid=False))
        for p in stream[i].get("players", ()):
            p.update(
                position=None,
                identity_status="unassigned",
                life_state="unknown",
                observation_ids=[],
            )


@pytest.mark.parametrize("drop", [False, True])
def test_distinct_static_positions_without_portrait_transfer(surface, drop):
    raw, route, source = _scene()
    if drop:
        _drop(raw, route, 150)
    before = deepcopy((raw, route, source))
    first, second = rule.proposals(raw, route, source)
    assert before == (raw, route, source)
    assert (first["player_uid"], second["player_uid"]) == ("a", "b")
    for w, start, xy in [(first, 30, [20, 30]), (second, 44, [20, 29])]:
        assert w["guide"] == "g"
        points = w["points"]
        assert [p["video_ms"] for p in points] == [
            i * 50 for i in range(start, 161) if not drop or i != 150
        ]
        assert [p["video_ms"] for p in points if p.get("break_before")] == (
            [7550] if drop else []
        )
        assert all(
            p["position"] == xy and p.keys() <= {"video_ms", "position", "break_before"}
            for p in points
        )


def test_disputed_tail_closes_only_its_own_interval(surface):
    raw, route, source = _scene()
    route["frames"][158]["players"][1].update(
        identity_status="ambiguous", position_candidates=[{"position": [26, 42]}]
    )
    first, second = rule.proposals(raw, route, source)
    assert first["points"][-1]["video_ms"] == 160 * 50
    assert second["points"][-1]["video_ms"] == 157 * 50


@pytest.mark.parametrize(
    "fault",
    [
        "bind",
        "partial",
        "duplicate_agent",
        "teleport",
        "different_team",
        "no_surface",
        "wall",
        "no_prior",
        "same_prior",
        "invalid_prior",
        "split_end",
        "simultaneous",
        "disputed",
        "recorded",
        "owned",
        "guide_missing",
        "guide_drift",
        "extra_guide",
        "guide_break",
        "weak_ally",
        "early_break",
        "conflict",
        "raw_entry_conflict",
        "exit_break",
        "off_map",
        "jump",
        "no_entry",
        "no_merge",
        "no_exit",
        "far_exit",
        "weak_contact",
        "single_identity",
        "tie",
        "competing",
        "claimed",
        "native_claim",
        "wrong_team",
        "duplicate",
        "suppressed",
        "arc",
        "pov",
        "claimed_anchor",
        "hidden_candidate",
        "life",
        "raw_death",
        "native_segment",
        "relocation",
        "guide_relocation",
        "occlusion",
        "human",
        "protected",
        "raw_layout",
        "cut",
        "replay",
        "tick_cut",
        "clock_gap",
        "long_dropout",
    ],
)
def test_abstain_if_either_hidden_player_or_guide_is_unsupported(
    surface, monkeypatch, fault
):
    raw, route, source = _scene()
    fs, nf, ticks = route["frames"], raw["frames"], raw["observations"]
    contact = ticks[17]["detections"][-1]
    if fault == "bind":
        source["map_name"] = "Bind"
    elif fault == "partial":
        raw["minimap_team_uid"] = "t"
    elif fault == "duplicate_agent":
        raw["roster"][2]["agent"] = "cypher"
    elif fault == "teleport":
        raw["roster"][0]["agent"] = "yoru"
    elif fault == "different_team":
        raw["roster"][0]["team_uid"] = "other"
    elif fault == "no_surface":
        monkeypatch.setattr(rule, "load", lambda *_: None)
    elif fault == "wall":
        surface.walk[:, :] = 0
    elif fault == "no_prior":
        fs[29]["players"][0]["position_source"] = "interpolated"
    elif fault == "same_prior":
        fs[43]["players"][1]["position"] = [20, 30]
    elif fault == "invalid_prior":
        fs[29]["players"][0]["position"] = [float("nan"), 0]
    elif fault == "split_end":
        fs[160]["players"][1]["position"] = [20, 29]
    elif fault == "simultaneous":
        for f in fs[30:44]:
            f["players"][1].update(position=None, method="expired_observer_prior")
    elif fault == "disputed":
        fs[70]["players"][0]["identity_status"] = "ambiguous"
    elif fault == "recorded":
        nf[70]["players"][0]["position"] = [20, 29]
    elif fault == "owned":
        fs[70]["players"][1]["observation_ids"] = ["g-70"]
    elif fault == "guide_missing":
        fs[25]["players"][2]["position"] = None
    elif fault == "guide_drift":
        for i in range(70, 90):
            fs[i]["players"][2]["position"] = [20, 32.5]
    elif fault == "extra_guide":
        for f in fs:
            f["players"][3]["position"] = [20, 30]
    elif fault == "guide_break":
        fs[55]["players"][2]["break_before"] = True
    elif fault == "weak_ally":
        for t in ticks[80:101]:
            t["detections"][2]["visual_identity_scores"] = {}
    elif fault == "early_break":
        fs[22]["players"][1]["break_before"] = True
    elif fault == "conflict":
        fs[24]["players"][1]["position"] = [40, 60]
    elif fault == "raw_entry_conflict":
        nf[22]["players"][1]["position"] = [38, 45]
    elif fault == "exit_break":
        fs[162]["players"][0]["break_before"] = True
    elif fault == "off_map":
        fs[162]["players"][0]["position"] = [1000, 0]
    elif fault == "jump":
        fs[161]["players"][1]["position"] = [20, 29.8]
    elif fault == "no_entry":
        for t in ticks[:4]:
            t["detections"][0]["visual_identity_scores"] = {}
    elif fault == "no_merge":
        for i in range(4, 14):
            ticks[i]["detections"][0]["visual_identity_scores"] = {}
    elif fault == "no_exit":
        for t in ticks[161:]:
            t["detections"][1]["visual_identity_scores"] = {}
    elif fault == "far_exit":
        fs[161]["players"][0]["position"] = [55, 55]
    elif fault == "weak_contact":
        for t in ticks[14:21]:
            t["detections"][-1]["detector_score"] = 0.3
    elif fault == "single_identity":
        for t in ticks[21:28]:
            t["detections"][-1]["visual_identity_scores"] = {"a": 0.9}
    elif fault == "tie":
        for t in ticks[14:21]:
            t["detections"][-1]["visual_identity_scores"]["b"] = 0.14
    elif fault == "competing":
        ticks[17]["detections"].append(dict(contact, detection_id="more"))
    elif fault in ("claimed", "native_claim"):
        for i in range(14, 21):
            (fs if fault == "claimed" else nf)[i]["players"][1]["observation_ids"] = [
                f"free-{i}"
            ]
    elif fault == "wrong_team":
        for t in ticks[14:21]:
            t["detections"][-1]["visual_team_uid"] = "other"
    elif fault == "duplicate":
        for t in ticks[14:21]:
            t["detections"][-1]["detection_id"] = "dup"
    elif fault == "suppressed":
        for t in ticks[14:21]:
            t["detections"][-1]["suppressed_uids"] = ["a"]
    elif fault == "arc":
        for t in ticks[14:21]:
            t["detections"][-1]["native_arc_evidence"] = {"team_uid": "other"}
    elif fault == "pov":
        ticks[69]["detections"][0]["named_pov_evidence"] = {"player_uid": "a"}
    elif fault == "claimed_anchor":
        nf[3]["players"][3]["observation_ids"] = ["a-3"]
    elif fault == "hidden_candidate":
        ticks[57]["detections"][1]["visual_identity_scores"]["a"] = 0.6
    elif fault == "life":
        fs[56]["players"][0]["life_state"] = "unknown"
    elif fault == "raw_death":
        nf[80]["players"][1]["life_state"] = "dead"
    elif fault == "native_segment":
        _drop(raw, route, 150)
        for i in (149, 151):
            nf[i]["players"][0]["life_segment_id"] = i
    elif fault in ("relocation", "guide_relocation"):
        raw["possible_visual_relocations"] = [
            dict(
                player_uid="g" if fault == "guide_relocation" else "b",
                previous_video_ms=2000,
                video_ms=9000,
            )
        ]
    elif fault == "occlusion":
        fs[88]["players"][1]["method"] = "native_teleport_occluded"
    elif fault == "human":
        nf[22]["players"][1]["provenance"] = {"human_confirmed": True}
    elif fault == "protected":
        fs[62]["players"][0]["verified_displacement"] = True
    elif fault == "raw_layout":
        nf[61]["view_valid"] = False
    elif fault == "cut":
        _drop(raw, route, 150)
        for t in (fs[150], nf[150]):
            t["validity"]["cut"] = True
    elif fault == "replay":
        ticks[75]["broadcast_replay"] = True
    elif fault == "tick_cut":
        ticks[87]["cut"] = True
    elif fault == "clock_gap":
        for stream in (fs, nf, ticks):
            for f in stream[103:]:
                f["video_ms"] += 1200
    elif fault == "long_dropout":
        for i in (148, 149, 150):
            _drop(raw, route, i)
    assert not rule.proposals(raw, route, source)


def _move_b(raw, route, i, xy):
    for stream in (raw, route):
        stream["frames"][i]["players"][1]["position"] = list(xy)
    next(
        d for d in raw["observations"][i]["detections"] if d["detection_id"] == f"b-{i}"
    )["center_plot"] = list(xy)


@pytest.mark.parametrize("xy", [[20.8, 29], [20, 28.2]])
def test_direct_stable_anchors_override_blended_prior_with_speed_limit(surface, xy):
    raw, route, source = _scene()
    for i in (12, 13, 161, 162, 163):
        _move_b(raw, route, i, xy)
    before = deepcopy((raw, route, source))
    first, second = rule.proposals(raw, route, source)
    assert before == (raw, route, source)
    assert all(p["position"] == [20, 30] for p in first["points"])
    assert second["points"][0]["position"] == pytest.approx(
        [(a + b) / 2 for a, b in zip(xy, [20, 29])]
    )
    assert all(p["position"] == pytest.approx(xy) for p in second["points"][1:])


@pytest.mark.parametrize("fault", ["moving", "tracked", "mismatch"])
def test_no_correction_from_uncertain_anchors(surface, fault):
    raw, route, source = _scene()
    for i in (12, 13):
        _move_b(raw, route, i, [20.8, 29])
    if fault == "moving":
        _move_b(raw, route, 12, [20.1, 29])
    elif fault == "tracked":
        raw["frames"][12]["players"][1]["position_source"] = "tracked"
    else:
        raw["frames"][12]["players"][1]["position"] = [20.5, 29]
    _, second = rule.proposals(raw, route, source)
    assert all(p["position"] == [20, 29] for p in second["points"])


def test_reject_correction_creating_exit_jump(surface):
    raw, route, source = _scene()
    for i in (12, 13):
        _move_b(raw, route, i, [20.8, 29])
    assert not rule.proposals(raw, route, source)


def test_no_correction_if_contacts_disagree_with_direct_anchors(surface):
    raw, route, source = _scene()
    for i in (12, 13, 161, 162, 163):
        _move_b(raw, route, i, [20.8, 29])
    raw["observations"][22]["detections"][-1]["center_plot"] = [19, 29]
    assert not rule.proposals(raw, route, source)


def test_no_correction_if_newer_solo_reading_supersedes_pair(surface):
    raw, route, source = _scene()
    _move_b(raw, route, 11, [20.8, 29])
    _move_b(raw, route, 12, [20.8, 29])
    # Only b has a strong identity vote on the next frame.
    next(
        d for d in raw["observations"][13]["detections"] if d["detection_id"] == "g-13"
    )["visual_identity_scores"]["g"] = 0.1
    _, second = rule.proposals(raw, route, source)
    assert all(p["position"] == [20, 29] for p in second["points"])
