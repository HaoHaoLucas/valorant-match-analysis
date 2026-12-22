"""Regression tests for retiring a false attribution without moving its owner."""

from copy import deepcopy

import pytest

from src.vod_enrichment.trajectory_track_mixed import repair


class Floor:
    def distance_at(self, xy):
        return 0


def _round(shared):
    roster = [
        dict(player_uid=u, team_uid="A", agent=u)
        for u in ("target", "peer", "other", "spare")
    ]
    frames, observations = [], []
    for i in range(81):
        detections, players = [], []
        for person in roster:
            u = person["player_uid"]
            pos = [20 + 0.3 * i, 35] if u in ("target", "peer") else [80, 85]
            if shared and u == "other":
                pos = [70, 55]
            oid = f"{u}-{i}"
            state = dict(
                player_uid=u,
                life_state="alive",
                life_segment_id=1,
                position=pos,
                position_source="observed",
                method="v2_track_assignment",
                observation_ids=[oid],
                identity_status="assigned",
            )
            if u == "target" and 10 < i < 70:
                state.update(position=[70, 55], identity_status="ambiguous")
                if i < 20 or i >= 60 or (not shared and 35 <= i <= 39):
                    state.update(
                        observation_ids=[],
                        position_source="interpolated",
                        method="v2_bracket",
                        support_ids=["target-10"],
                    )
                    if i >= 60:
                        state.update(
                            method="v2_last_or_next_location",
                            position_source="prior_only",
                        )
                    if 35 <= i <= 39:
                        state.update(
                            method="occluded_peer_prediction",
                            predicted_peer_uid="other",
                            offset_source="relative_motion",
                            occlusion_anchors="bracketed",
                        )
                elif shared:
                    state.update(
                        position_source="group_shared", observation_ids=[f"other-{i}"]
                    )
                else:
                    state.update(position_source="tracked")
            elif u == "target" and i == 70:
                state.update(
                    break_before=True, boundary_reason="unsupported_prior_reacquisition"
                )
            elif u == "target" and i == 10 and not shared:
                state.update(identity_support_ids=[oid, "target-20"])
            if state["observation_ids"] == [oid]:
                detections.append(
                    dict(
                        detection_id=oid,
                        center_plot=state["position"],
                        visual_team_uid="A",
                        detector_score=0.95,
                        visual_identity_scores={
                            u: 0.97 if state["position_source"] == "observed" else 0.1
                        },
                    )
                )
            players.append(state)
        if not shared and i <= 10:
            detections.append(
                dict(
                    detection_id=f"mark-{i}",
                    center_plot=[70, 55],
                    detector_score=0.45,
                    visual_team_uid="A",
                )
            )
        frames.append(
            dict(video_ms=100 * i, round_uid="m-r001", players=players, view_valid=True)
        )
        observations.append(
            dict(video_ms=100 * i, view_valid=True, detections=detections)
        )
    meta = dict(
        asset_id="v", map_uid="m", roster=roster, coordinate_space="plot_percent"
    )
    raw = dict(
        **meta,
        frames=deepcopy(frames),
        observations=observations,
        avatar_diameter_px=18,
        provenance=dict(media_sha256="hash"),
    )
    # The reset comes from the tracker. The original capture stays continuous.
    raw["frames"][70]["players"][0].pop("break_before")
    raw["frames"][70]["players"][0].pop("boundary_reason")
    routes = dict(**meta, frames=frames, provenance=dict(upstream=raw["provenance"]))
    source = dict(
        media_sha256="hash",
        roster=roster,
        avatar_diameter_px=18,
        map_id="m",
        registration=dict(rect=[0, 0, 400, 400]),
    )
    return raw, routes, source


@pytest.mark.parametrize("shared", [True, False])
def test_resolve_detour(shared):
    raw, d, src = _round(shared)
    frozen, before = deepcopy(raw), deepcopy(d)
    receipt = repair(raw, d, src, surface=Floor())
    assert receipt["applied_cells"] == (59 if shared else 60)
    assert raw == frozen
    (window,) = receipt["windows"]
    assert window["status"] == "accepted"
    assert window["position_start"] == 1100
    assert window["end"] == 6900
    if shared:
        assert not window["rejected_roots"]
        assert len(window["attribution_only_ids"]) == 40
    else:
        assert len(window["rejected_roots"]) == 35
        assert not window["attribution_only_ids"]
        assert d["frames"][10]["players"][0]["identity_support_ids"] == ["target-10"]
    for i, (frame, old) in enumerate(zip(d["frames"], before["frames"], strict=True)):
        p = frame["players"][0]
        assert frame["players"][1:] == old["players"][1:]
        if not 10 < i < 70:
            assert p["position"] == old["players"][0]["position"]
            continue
        assert p["position"] == pytest.approx([20 + 0.3 * i, 35], abs=0.2)
        assert p["identity_status"] == "ambiguous"
        assert p["identity_candidates"] == ["target", "peer"]
        assert p["support_ids"] and not p["observation_ids"]
        assert "predicted_peer_uid" not in p
        assert "occlusion_anchors" not in p
        if shared:
            assert "rejected_observation_ids" not in p
    assert not repair(raw, d, src, surface=Floor())["applied_cells"]


def test_keep_other_identity_vote_without_direct_ownership():
    raw, d, src = _round(True)
    target, _, other, _ = d["frames"][35]["players"]
    target.update(position_source="tracked")
    other.update(
        position_source="interpolated",
        method="v2_bracket",
        observation_ids=[],
        identity_support_ids=["other-35"],
    )
    before = deepcopy(other)
    receipt = repair(raw, d, src, surface=Floor())
    (window,) = receipt["windows"]
    assert "other-35" in window["attribution_only_ids"]
    assert before == d["frames"][35]["players"][2]
    assert not d["frames"][35]["players"][0].get("rejected_observation_ids")


@pytest.mark.parametrize("shared", [True, False])
@pytest.mark.parametrize(
    "case",
    [
        "digest",
        "team_scope",
        "cut",
        "raw_cut",
        "jump",
        "death",
        "life",
        "prior_human",
        "raw_human",
        "human",
        "other_jump",
        "peer_cut",
        "peer_life",
        "wrong_return",
        "anchor_cut",
        "explicit",
        "strong",
        "conflicting_use",
        "off_surface",
        "unconfirmed",
        "no_reset",
        "carrier",
        "ambiguous_path",
        "other_position",
        "ineligible",
        "invalid_center",
    ],
)
def test_reject_unsafe_detours(shared, case):
    raw, d, src = _round(shared)
    floor = Floor()
    f = d["frames"][35]
    p, peer, other, spare = f["players"]
    if case == "digest":
        src["media_sha256"] = "different"
    elif case == "team_scope":
        raw["minimap_team_uid"] = "A"
    elif case == "cut":
        f["cut"] = True
    elif case == "raw_cut":
        raw["frames"][35]["cut"] = True
    elif case == "jump":
        p["verified_displacement"] = True
    elif case == "death":
        p["life_state"] = "dead"
    elif case == "life":
        p["life_segment_id"] = 2
    elif case == "prior_human":
        d["frames"][10]["players"][0]["provenance"] = dict(human_confirmed=True)
    elif case == "raw_human":
        raw["frames"][35]["players"][0]["provenance"] = dict(human_confirmed=True)
    elif case == "human":
        p["provenance"] = dict(human_confirmed=True)
    elif case == "other_jump":
        other["verified_displacement"] = True
    elif case == "peer_cut":
        peer["break_before"] = True
    elif case == "peer_life":
        raw["frames"][32]["players"][1]["life_segment_id"] = 3
    elif case == "wrong_return":
        raw["observations"][70]["detections"][0]["visual_team_uid"] = "B"
    elif case == "anchor_cut":
        d["frames"][71]["cut"] = True
    elif case in ("strong", "explicit"):
        det = dict(
            detection_id="conflict",
            center_plot=[60, 60],
            detector_score=0.98,
            visual_identity_scores={"target": 0.98},
            visual_team_uid="A",
        )
        if case == "explicit":
            det.update(named_pov_evidence={"player_uid": "target"})
        raw["observations"][35]["detections"].append(det)
    elif case == "conflicting_use":
        spare["identity_support_ids"] = ["other-25" if shared else "target-25"]
    elif case == "off_surface":
        floor.distance_at = lambda pos: 3
    elif case == "unconfirmed":
        if shared:
            for frame in d["frames"][20:60]:
                frame["players"][2].update(observation_ids=[])
        else:
            for obs in raw["observations"][:11]:
                obs["detections"].pop()
    elif case == "no_reset":
        d["frames"][70]["players"][0].pop("boundary_reason")
    elif case == "carrier":
        raw["spike_carrier_samples"] = {
            str(t): dict(
                video_ms=t,
                player_uid="target",
                method="named_hud_and_minimap_spike",
                hud_badge_score=0.98,
                center=[70, 55],
                radius_percent=4,
                evidence_ids=[str(t)],
            )
            for t in (3000, 3200, 3400)
        }
    elif case == "ambiguous_path":
        for i in range(11, 70):
            d["frames"][i]["players"][3]["position"] = [20 + 0.3 * i, 36]
            raw["observations"][i]["detections"][-1]["center_plot"] = [20 + 0.3 * i, 36]
    elif case == "other_position":
        if shared:
            other["position"] = [65, 65]
        else:
            p["offset_source"] = "unknown"
    elif case == "ineligible":
        d["frames"][25]["players"][0]["observation_ids"] = ["peer-25"]
    elif case == "invalid_center":
        d["frames"][25]["players"][0]["position"] = [0, 0]
    before = deepcopy(d)
    assert not repair(raw, d, src, surface=floor)["applied_cells"]
    assert before == d
