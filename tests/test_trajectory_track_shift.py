"""Named ultimate and native overlap evidence must agree on both boundaries."""

from copy import deepcopy

import numpy as np
import pytest

from src.vod_enrichment import trajectory_track_shift as shift


class Floor:
    def distance_at(self, xy):
        return 0


def _setup():
    roster = [
        dict(player_uid=u, name=u, team_uid="A", agent=agent)
        for u, agent in (("a", "omen"), ("b", "sage"))
    ]
    meta = dict(
        map_uid="m", asset_id="v", coordinate_space="plot_percent", roster=roster
    )
    frames = []
    ticks = []
    for t in range(0, 6001, 50):
        players = []
        detections = []
        for uid in ("a", "b"):
            site = [42, 41] if uid == "b" else [89, 65] if t <= 2000 else [48, 41]
            state = dict(
                player_uid=uid,
                position=site,
                life_state="alive",
                life_segment_id=1,
                observation_ids=[],
                identity_status="assigned",
                method="v2_track_assignment",
                position_source="observed",
                break_before=False,
            )
            if uid == "a" and 2000 < t < 5000:
                state.update(
                    position=[61, 50],
                    method="v2_bracket",
                    position_source="interpolated",
                    identity_status="ambiguous",
                    support_ids=["a2000", "a5000"],
                )
            elif t % 100 == 0:
                oid = f"{uid}{t}"
                state.update(observation_ids=[oid])
                detections.append(
                    dict(
                        detection_id=oid,
                        center_plot=site,
                        visual_team_uid="A",
                        detector_score=0.96,
                        visual_identity_scores={uid: 0.96},
                    )
                )
            players.append(state)
        frames.append(
            dict(video_ms=t, view_valid=True, players=players, round_uid="m-r001")
        )
        if t % 100 == 0:
            ticks.append(dict(video_ms=t, view_valid=True, detections=detections))
    hud = []
    for t in (300, 500, 700, 900):
        ready = t < 700
        slot = dict(
            player_uid="a",
            slot_index=0,
            identity_status="assigned",
            raw=dict(
                name=dict(value="a"),
                agent=dict(value="omen", score=0.96),
                ultimate=dict(
                    raw=dict(is_full=ready, white_pixel_ratio=0.6 if ready else 0.01)
                ),
            ),
        )
        hud.append(
            dict(
                round_uid="m-r001",
                video_ms=t,
                layout=dict(coordinate_transform_valid=True),
                hud_life=dict(slots=[slot]),
            )
        )
    raw = dict(
        **meta,
        frames=deepcopy(frames),
        observations=ticks,
        route_hud=hud,
        avatar_diameter_px=16,
        provenance=dict(media_sha256="h"),
    )
    routes = dict(**meta, frames=frames, provenance=dict(upstream=raw["provenance"]))
    src = dict(
        map_id="m",
        media_sha256="h",
        roster=roster,
        avatar_diameter_px=16,
        registration=dict(
            rect=[0, 0, 400, 400], homography=[[0.25, 0, 0], [0, 0.25, 0], [0, 0, 1]]
        ),
    )
    return raw, routes, src


def _images(src, media, ticks, scale):
    frames = {}
    for t in ticks:
        image = np.full((400, 400, 3), 180, dtype=np.uint8)
        if 2000 < t < 5000:
            image[167:171, 165:171] = 25
        frames[t] = (t, image)
    return frames


def test_landing_under_teammate_is_an_estimate(monkeypatch):
    raw, routes, src = _setup()
    before, old = deepcopy((raw, routes))
    monkeypatch.setattr(shift, "registered_crops", _images)
    result = shift.repair(raw, routes, src, surface=Floor())
    assert result["applied_cells"] == 59
    (window,) = result["windows"]
    assert window["first_absence_ms"] == 2100 and window["separation_ms"] == 4950
    assert window["hud_times"] == [300, 500, 700, 900]
    assert raw == before
    for f, g in zip(routes["frames"], old["frames"], strict=True):
        t = f["video_ms"]
        if not 2000 < t < 5000:
            assert f == g
            continue
        p, q = f["players"]
        assert q == g["players"][1]
        assert p["position"] == (
            [89, 65] if t < 2100 else [42, 41] if t < 4950 else [48, 41]
        )
        assert p["break_before"] == (t in (2100, 4950))
        assert p["identity_status"] == "ambiguous" and not p["observation_ids"]
        assert (
            p["position_source"] == "extrapolated"
            and p["support_ids"][:2] == window["anchors"]
        )
    assert not shift.repair(raw, routes, src, surface=Floor())["applied_cells"]


@pytest.mark.parametrize(
    "case",
    [
        "missing_video",
        "no_hud",
        "bad_ring",
        "different_name",
        "different_slot",
        "weak_portrait",
        "other_round",
        "different_agent",
        "scope",
        "replay",
        "raw_cut",
        "dead",
        "life_segment",
        "verified",
        "peer_break",
        "human",
        "foreign_support",
        "competing",
        "short_distance",
        "no_darkening",
        "early_shadow",
        "late_shadow",
        "unstable",
        "raw_break",
        "not_registered",
    ],
)
def test_incomplete_or_conflicting_evidence_preserves_route(monkeypatch, case):
    raw, d, src = _setup()
    frames = d["frames"]
    hud = raw["route_hud"]
    slot = hud[0]["hud_life"]["slots"][0]
    p = frames[61]["players"][0]

    def read(*args):
        images = _images(*args)
        if case == "no_darkening":
            images = {t: (t, images[2000][1]) for t in images}
        if case == "early_shadow":
            for t in images:
                if t <= 2000:
                    images[t] = (t, images[2100][1])
        if case == "late_shadow":
            for t in images:
                if t >= 5000:
                    images[t] = (t, images[2100][1])
        return images

    if case != "missing_video":
        monkeypatch.setattr(shift, "registered_crops", read)
    if case == "no_hud":
        raw.pop("route_hud")
    elif case == "bad_ring":
        slot["raw"]["ultimate"]["raw"]["is_full"] = False
    elif case == "different_name":
        slot["raw"]["name"]["value"] = "b"
    elif case == "different_slot":
        slot["slot_index"] = 1
    elif case == "weak_portrait":
        slot["raw"]["agent"]["score"] = 0.3
    elif case == "other_round":
        hud[0]["round_uid"] = "m-r002"
    elif case == "different_agent":
        raw["roster"][0]["agent"] = "chamber"
    elif case == "scope":
        raw["minimap_team_uid"] = "A"
    elif case == "replay":
        frames[70]["validity"] = {"broadcast_replay": True}
    elif case == "raw_cut":
        raw["frames"][60]["cut"] = True
    elif case == "dead":
        p["life_state"] = "dead"
    elif case == "life_segment":
        p["life_segment_id"] = 2
    elif case == "verified":
        p["verified_displacement"] = True
    elif case == "peer_break":
        frames[71]["players"][1]["break_before"] = True
    elif case == "human":
        p["provenance"] = {"human_confirmed": True}
    elif case == "foreign_support":
        p["support_ids"].append("foreign")
    elif case == "competing":
        raw["observations"][31]["detections"][0]["visual_identity_scores"]["a"] = 0.9
    elif case == "short_distance":
        frames[40]["players"][0]["position"] = [52, 41]
    elif case == "unstable":
        frames[104]["players"][0]["position"] = [99, 99]
    elif case == "raw_break":
        raw["frames"][80]["players"][0]["break_before"] = True
    elif case == "not_registered":
        src["registration"].pop("homography")
    before = deepcopy(d)
    assert not shift.repair(raw, d, src, surface=Floor())["applied_cells"]
    assert d == before
