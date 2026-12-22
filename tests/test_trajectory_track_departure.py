"""A departing pair can disprove a distant, fading team-colored mark."""

from copy import deepcopy

import pytest

from src.vod_enrichment.trajectory_track_departure import repair


class Floor:
    def distance_at(self, xy):
        return 0


def _round(*, fading=False):
    roster = [
        dict(player_uid=u, team_uid="A", agent=u) for u in ["runner", "ally", "other"]
    ]
    meta = dict(
        map_uid="m", asset_id="v", coordinate_space="plot_percent", roster=roster
    )
    frames = []
    obs = []
    for i in range(51):
        players = []
        boxes = []

        def add(oid, xy, uid, score=0.99, team="A"):
            boxes.append(
                dict(
                    detection_id=oid,
                    center_plot=xy,
                    visual_team_uid=team,
                    visual_identity_scores={uid: score},
                    detector_score=0.94,
                )
            )

        for u in ("runner", "ally", "other"):
            oid = f"{u}-{i}"
            pos = [30 + i * 0.4, 50] if u != "other" else [15, 15]
            p = dict(
                player_uid=u,
                life_state="alive",
                life_segment_id=1,
                method="v2_track_assignment",
                position_source="observed",
                position=pos,
                identity_status="assigned",
                observation_ids=[oid],
            )
            if u != "runner" or i >= 40:
                add(oid, pos, u)
            elif 10 <= i <= 20:
                p["position"] = [30, 25]
                add(oid, p["position"], u, 0.02, "B")
            else:
                p.update(
                    position=[30, 25],
                    position_source="prior_only",
                    method="v2_last_or_next_location",
                    identity_status="ambiguous",
                    observation_ids=[],
                    support_ids=["runner-10"] if i < 10 else ["runner-20"],
                )
                if fading and 21 <= i <= 32:
                    add(f"fade-{i}", [30, 25], u, 0.95 if i < 26 else 0)
                if not fading and i >= 23:
                    add(f"free-{i}", [pos[0], 50.5], u, 0.6)
            players.append(p)
        frames.append(
            dict(video_ms=i * 100, players=players, view_valid=True, round_uid="m-r001")
        )
        obs.append(dict(video_ms=i * 100, view_valid=True, detections=boxes))
    raw = dict(
        **meta,
        frames=deepcopy(frames),
        observations=obs,
        avatar_diameter_px=18,
        provenance=dict(media_sha256="h"),
    )
    d = dict(**meta, frames=frames, provenance=dict(upstream=raw["provenance"]))
    src = dict(
        map_id="m",
        media_sha256="h",
        roster=roster,
        avatar_diameter_px=18,
        registration=dict(rect=[0, 0, 400, 400]),
    )
    return raw, d, src


@pytest.mark.parametrize("fading", [False, True])
def test_restore_backed_departure_and_preserve_foreground(fading):
    raw, d, src = _round(fading=fading)
    original = deepcopy(d)
    frozen = deepcopy(raw)
    result = repair(raw, d, src, surface=Floor())
    assert result["applied_cells"] == 40
    assert raw == frozen
    assert d["frames"][40:] == original["frames"][40:]
    assert bool(result["windows"][0]["faded_ids"]) == fading
    for i, f in enumerate(d["frames"][:40]):
        p = f["players"][0]
        assert f["players"][1:] == original["frames"][i]["players"][1:]
        assert p["position"] == pytest.approx([30 + i * 0.4, 50], abs=0.65)
        assert not p["observation_ids"] and p["identity_status"] == "ambiguous"
        assert set(p["support_ids"]).isdisjoint(result["windows"][0]["rejected_roots"])
    assert repair(raw, d, src, surface=Floor())["applied_cells"] == 0


@pytest.mark.parametrize(
    "case",
    [
        "no_color_conflict",
        "unknown",
        "human",
        "cut",
        "life",
        "relocation",
        "break",
        "unconfirmed",
        "camera",
        "scope",
        "wrong_video",
        "duplicate",
        "no_fade",
        "owned",
        "teleport",
        "pov",
        "other_center",
        "peer_cut",
        "source_gap",
        "too_far",
    ],
)
def test_preserve_unproven_or_protected_route(case):
    raw, d, src = _round(fading=case in ("owned", "no_fade"))
    fs = d["frames"]
    obs = raw["observations"]
    p = fs[8]["players"][0]
    if case == "no_color_conflict":
        for t in range(10, 21):
            obs[t]["detections"][0]["visual_team_uid"] = "A"
    if case == "unknown":
        p.update(life_state="unknown")
    if case == "human":
        p["provenance"] = {"human_confirmed": True}
    if case == "cut":
        fs[16]["cut"] = True
    if case == "life":
        p["life_segment_id"] = 2
    if case == "relocation":
        p["verified_displacement"] = True
    if case == "break":
        p["break_before"] = True
    if case == "unconfirmed":
        for t in range(40, 51):
            obs[t]["detections"][0]["visual_identity_scores"] = {}
    if case == "camera":
        p["camera_gap_estimate"] = True
    if case == "scope":
        src["minimap_team_uid"] = "A"
    if case == "wrong_video":
        src["media_sha256"] = "other"
    if case == "duplicate":
        for f, o in zip(fs, obs, strict=True):
            v = f["players"][2]
            v["position"] = f["players"][1]["position"]
            o["detections"][-1]["center_plot"] = v["position"]
    if case == "no_fade":
        obs[30]["detections"][0]["visual_identity_scores"] = {"runner": 0.95}
    if case == "owned":
        fs[28]["players"][2]["identity_support_ids"] = ["fade-28"]
    if case == "teleport":
        src["roster"][0]["agent"] = "omen"
    if case == "pov":
        obs[13]["detections"][0]["named_pov_evidence"] = {"player_uid": "runner"}
    if case == "other_center":
        obs[4]["detections"].append(
            dict(
                detection_id="other-position",
                visual_team_uid="A",
                detector_score=0.93,
                visual_identity_scores={"runner": 0.9},
                center_plot=[70, 80],
            )
        )
    if case == "peer_cut":
        raw["frames"][17]["players"][1]["break_before"] = True
    if case == "source_gap":
        raw["frames"][22]["view_valid"] = False
    if case == "too_far":
        for i in range(40, 51):
            fs[i]["players"][0]["position"] = [75, 80]
            obs[i]["detections"][0]["center_plot"] = [75, 80]
    original = deepcopy(d)
    assert not repair(raw, d, src, surface=Floor())["applied_cells"]
    assert d == original
