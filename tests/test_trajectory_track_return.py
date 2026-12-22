"""Only independent native sightings can reopen a background hold."""

from copy import deepcopy

import pytest

from src.vod_enrichment.trajectory_track_return import repair


class Floor:
    def distance_at(self, xy):
        return 7 if xy[0] < 15 else 0


def _scene():
    roster = [dict(player_uid=u, team_uid="A", agent=u) for u in ("runner", "peer")]
    meta = dict(
        map_uid="m", asset_id="v", coordinate_space="plot_percent", roster=roster
    )
    frames, ticks = [], []
    for i in range(14):
        boxes = []
        players = []
        for u in ("runner", "peer"):
            is_prior = u == "runner" and 1 <= i < 10
            oid = f"{u}-{i}"
            xy = [8, 70] if u == "runner" and i < 10 else [44, 64]
            p = dict(
                player_uid=u,
                life_state="unknown" if i < 3 else "alive",
                life_segment_id=None,
                position=xy,
                observation_ids=[oid],
                identity_status="assigned",
                method="v2_track_assignment",
                position_source="observed",
                break_before=False,
            )
            if i < 3:
                p.update(conditional_alive=True)
            if is_prior:
                p.update(
                    method="v2_last_or_next_location",
                    observation_ids=[],
                    support_ids=["runner-0"],
                    position_source="prior_only",
                    identity_status="ambiguous",
                    uncertainty={"radius_percent": 12},
                )
            if u == "runner" and i == 10:
                p.update(
                    break_before=True, boundary_reason="unsupported_prior_reacquisition"
                )
            players.append(p)
            if not is_prior or i >= 7:
                boxes.append(
                    dict(
                        detection_id=oid,
                        center_plot=[44, 63] if is_prior else xy,
                        detector_score=0.94,
                        visual_team_uid="A",
                        visual_identity_scores={u: 0.99},
                    )
                )
        frames.append(
            dict(video_ms=i * 100, view_valid=True, players=players, round_uid="m-r001")
        )
        ticks.append(dict(video_ms=i * 100, view_valid=True, detections=boxes))
    raw = dict(
        **meta,
        frames=deepcopy(frames),
        observations=ticks,
        avatar_diameter_px=18,
        provenance=dict(media_sha256="h"),
    )
    routes = dict(**meta, frames=frames, provenance=dict(upstream=raw["provenance"]))
    source = dict(
        map_id="m",
        media_sha256="h",
        roster=roster,
        avatar_diameter_px=18,
        registration=dict(rect=[0, 0, 400, 400]),
    )
    # The tracker reset belongs to the solved route, not the original capture.
    reset = raw["frames"][10]["players"][0]
    reset.pop("boundary_reason")
    reset["break_before"] = False
    return raw, routes, source


def test_opening_prior_stops_at_first_live_frame():
    raw, routes, source = _scene()
    frozen = deepcopy(raw)
    old = deepcopy(routes["frames"])
    receipt = repair(raw, routes, source, surface=Floor())
    assert receipt["applied_cells"] == 7
    (window,) = receipt["windows"]
    assert window["independent_ids"] == ["runner-7", "runner-8", "runner-9"]
    assert raw == frozen
    frames = routes["frames"]
    assert frames[:3] == old[:3]
    assert frames[10:] == old[10:]
    for i in range(3, 10):
        p, peer = frames[i]["players"]
        assert peer == old[i]["players"][1]
        assert p["position"] == [44, 64]
        assert p["observation_ids"] == []
        assert p["support_ids"] == window["anchors"] + window["independent_ids"]
        assert p["identity_status"] == "ambiguous"
        assert p["position_source"] == "extrapolated"
        assert p["uncertainty"]["radius_percent"] == 12
        assert p["break_before"] == (i == 3)
    again = deepcopy(routes)
    assert repair(raw, routes, source, surface=Floor())["applied_cells"] == 0
    assert routes == again


@pytest.mark.parametrize(
    "case",
    [
        "on_map",
        "missing_map",
        "wrong_source",
        "team_only",
        "no_return",
        "used",
        "not_live",
        "life_segment",
        "verified",
        "boundary",
        "raw_cut",
        "raw_break",
        "prediction",
        "wrong_team",
        "duplicate",
        "weak",
        "unoccupied",
        "rival",
        "human",
        "missing_prior",
        "pov",
        "late_break",
        "return_gap",
        "dead_before",
    ],
)
def test_reject_incomplete_or_protected_return(case):
    raw, d, src = _scene()
    f, ticks = d["frames"], raw["observations"]
    live = f[5]["players"][0]
    box = ticks[7]["detections"][0]
    floor = Floor()
    if case == "on_map":
        floor.distance_at = lambda xy: 0
    elif case == "missing_map":
        floor = None
    elif case == "wrong_source":
        src["media_sha256"] = "other"
    elif case == "team_only":
        src["minimap_team_uid"] = "A"
    elif case == "no_return":
        f[10]["players"][0]["break_before"] = False
    elif case == "used":
        f[7]["players"][1]["identity_support_ids"] = ["runner-7"]
    elif case == "not_live":
        live["life_state"] = "unknown"
    elif case == "life_segment":
        live["life_segment_id"] = 2
    elif case == "verified":
        live["verified_displacement"] = True
    elif case == "boundary":
        live["boundary_reason"] = "teleport"
    elif case == "raw_cut":
        raw["frames"][5]["cut"] = True
    elif case == "raw_break":
        raw["frames"][4]["players"][0]["break_before"] = True
    elif case == "prediction":
        live["position_source"] = "tracked"
    elif case == "wrong_team":
        box["visual_team_uid"] = "B"
    elif case == "duplicate":
        ticks[7]["detections"].append(dict(box, detection_id="second"))
        ticks[8]["detections"].pop(0)
    elif case == "weak":
        box["detector_score"] = 0.3
    elif case == "unoccupied":
        ticks[5]["detections"].clear()
    elif case == "rival":
        ticks[5]["detections"].append(
            dict(box, detection_id="elsewhere", center_plot=[60, 60])
        )
    elif case == "human":
        live["provenance"] = {"human_confirmed": True}
    elif case == "missing_prior":
        f[2]["players"][0]["support_ids"] = ["absent"]
    elif case == "pov":
        ticks[5]["detections"][0]["named_pov_evidence"] = {"player_uid": "runner"}
    elif case == "late_break":
        f[11]["players"][0].update(break_before=True, boundary_reason="relocation")
    elif case == "return_gap":
        ticks[12]["detections"][0]["detector_score"] = 0.1
    elif case == "dead_before":
        f[1]["players"][0]["life_state"] = "dead"
    old = deepcopy(d)
    assert repair(raw, d, src, surface=floor)["applied_cells"] == 0
    assert d == old
