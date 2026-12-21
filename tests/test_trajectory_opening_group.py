"""Regression checks for opening holds and paired departures from a moving group."""

from copy import deepcopy
from math import pi, sin

import pytest

from src.vod_enrichment.trajectory_opening_group import repair


class Floor:
    def distance_at(self, xy):
        return 0


def _round(opening):
    roster = [
        dict(player_uid=u, team_uid="A", agent=u)
        for u in ("target", "peer", "first", "second")
    ]
    frames, observations = [], []
    start = 0 if opening else 11
    for i in range(81):
        t = i * 100
        players, detections = [], []
        x = 20 + 0.4 * i
        y = 30 + 12 * sin(pi * (i - 10) / 60)
        for person in roster:
            u = person["player_uid"]
            oid = f"{u}-{i}"
            xy = [x, y] if u == "peer" else [x, 30] if u == "target" else [80, 85]
            state = dict(
                player_uid=u,
                position=xy,
                method="v2_track_assignment",
                life_state="alive",
                life_segment_id=1,
                identity_status="assigned",
                position_source="observed",
                observation_ids=[oid],
            )
            if u == "target" and start <= i < 70:
                state.update(
                    method="v2_last_or_next_location" if opening else "v2_bracket",
                    position_source="prior_only" if opening else "interpolated",
                    position=[48, 30] if opening else xy,
                    observation_ids=[],
                    identity_status="ambiguous",
                    support_ids=["target-70"]
                    if opening
                    else ["target-10", "target-70"],
                )
            elif (u == "first" and 15 <= i < 30) or (u == "second" and 40 <= i < 55):
                state.update(
                    position=[x, y],
                    position_source="group_shared",
                    observation_ids=[f"peer-{i}"],
                )
            else:
                detections.append(
                    dict(
                        detection_id=oid,
                        center_plot=xy,
                        detector_score=0.95,
                        visual_team_uid="A",
                        visual_identity_scores={u: 0.97},
                    )
                )
            players.append(state)
        frames.append(
            dict(video_ms=t, round_uid="m-r001", players=players, view_valid=True)
        )
        observations.append(dict(video_ms=t, view_valid=True, detections=detections))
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
    routes = dict(**meta, frames=frames, provenance=dict(upstream=raw["provenance"]))
    source = dict(
        media_sha256="hash",
        roster=roster,
        avatar_diameter_px=18,
        map_id="m",
        registration=dict(rect=[0, 0, 400, 400]),
    )
    return raw, routes, source


@pytest.mark.parametrize("opening", [True, False])
def test_retrace_only_unsupported_frames(opening):
    raw, routes, source = _round(opening)
    before = deepcopy(routes)
    frozen = deepcopy(raw)
    receipt = repair(raw, routes, source, surface=Floor())
    assert receipt["applied_cells"] == (70 if opening else 59)
    assert frozen == raw
    for i, (f, old) in enumerate(zip(routes["frames"], before["frames"], strict=True)):
        if i >= 70 or (not opening and i <= 10):
            assert f == old
            continue
        assert f["players"][1:] == old["players"][1:]
        p = f["players"][0]
        assert p["identity_status"] == "ambiguous"
        assert p["identity_candidates"] == ["target", "peer"]
        assert p["position_source"] == ("extrapolated" if opening else "interpolated")
        assert not p["observation_ids"]
        assert p["support_ids"]
    assert routes["frames"][40]["players"][0]["position"][1] > 41
    assert "target-70" in routes["frames"][60]["players"][0]["support_ids"]
    assert not repair(raw, routes, source, surface=Floor())["applied_cells"]


@pytest.mark.parametrize("opening", [True, False])
@pytest.mark.parametrize(
    "case",
    [
        "cut",
        "raw_cut",
        "dead",
        "jump",
        "peer_jump",
        "life",
        "peer_dead",
        "marked",
        "conflict",
        "edge",
        "ownership",
        "portrait",
        "wrong_anchor",
        "explicit",
        "support",
        "evidence",
        "surface",
        "digest",
        "team_scope",
        "anchor_cut",
        "peer_gap",
        "badge",
    ],
)
def test_reject_incomplete_or_contradicted_window(case, opening):
    raw, routes, source = _round(opening)
    floor = Floor()
    f = routes["frames"][35]
    p, v = f["players"][:2]
    if case == "cut":
        f["cut"] = True
    if case == "raw_cut":
        raw["frames"][24]["cut"] = True
    if case == "dead":
        p["life_state"] = "dead"
    if case == "jump":
        p["break_before"] = True
    if case == "peer_jump":
        raw["frames"][13]["players"][1]["verified_displacement"] = True
    if case == "life":
        p["life_segment_id"] = 3
    if case == "peer_dead":
        v["life_state"] = "dead"
    if case == "marked":
        p["provenance"] = dict(human_confirmed=True)
    if case == "conflict":
        p["identity_conflict"] = True
    if case == "edge":
        routes["frames"][70]["players"][0]["position"] = [55, 55]
    if case == "ownership":
        p["observation_ids"] = ["peer-35"]
    if case == "portrait":
        for obs in raw["observations"][72:]:
            obs["detections"][0]["visual_identity_scores"] = {}
    if case == "wrong_anchor":
        raw["observations"][70]["detections"][0]["visual_team_uid"] = "B"
    if case == "explicit":
        raw["observations"][35]["detections"].append(
            dict(
                detection_id="other",
                center_plot=[10, 10],
                detector_score=0.91,
                visual_team_uid="A",
                visual_identity_scores={"target": 0.95},
            )
        )
    if case == "support":
        p["support_ids"] = ["other"]
    if case == "evidence":
        p["rejected_observation_ids"] = ["old"]
    if case == "surface":
        floor = None
    if case == "digest":
        source["media_sha256"] = "elsewhere"
    if case == "team_scope":
        source["minimap_team_uid"] = "A"
    if case == "anchor_cut":
        raw["frames"][71]["cut"] = True
    if case == "peer_gap":
        for obs in raw["observations"][30:45]:
            obs["detections"][0]["detector_score"] = 0.1
    if case == "badge":
        raw["spike_carrier_samples"] = {
            str(t): dict(
                video_ms=t,
                player_uid="target",
                method="named_hud_and_minimap_spike",
                hud_badge_score=0.8,
                center=[70, 80],
                radius_percent=2,
                evidence_ids=[str(t)],
            )
            for t in (2000, 2300, 2600)
        }
    before = deepcopy(routes)
    assert not repair(raw, routes, source, surface=floor)["applied_cells"]
    assert routes == before


def test_one_sided_hold_needs_repeated_group_changes():
    raw, routes, source = _round(True)
    for f in routes["frames"][40:55]:
        f["players"][3]["observation_ids"] = []
    assert not repair(raw, routes, source, surface=Floor())["applied_cells"]
