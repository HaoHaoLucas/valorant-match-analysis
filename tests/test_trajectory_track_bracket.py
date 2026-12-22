"""A bad bracket is replaceable only with an independently witnessed teammate."""

from copy import deepcopy

import pytest

from src.vod_enrichment.trajectory_track_bracket import repair


class Floor:
    def distance_at(self, xy):
        return 0


def _round(kind):
    opening = kind == "opening"
    flash = kind == "flash"
    roster = [
        dict(player_uid=u, team_uid="A", agent=a)
        for u, a in (("target", "viper"), ("peer", "jett"), ("other", "skye"))
    ]
    frames, observations = [], []
    first = 40 if flash else 58
    last = 40 if flash else 61
    for i in range(81):
        visible = not opening or i >= 10
        x = 20 + i * (0.1 if kind == "return" else 0.35)
        players, detections = [], []
        for person in roster:
            u = person["player_uid"]
            oid = f"{u}-{i}"
            xy = [x, 30] if u != "other" else [85, 80]
            target = u == "target"
            if target and not opening and first <= i <= last:
                xy = [45, 55]
            if target and i >= 70:
                xy = [x, 31]
            p = dict(
                player_uid=u,
                position=xy,
                position_source="observed",
                method="v2_track_assignment",
                observation_ids=[oid],
                identity_status="assigned",
                life_state="alive",
                life_segment_id=1,
            )
            players.append(p)
            if not visible:
                p.update(
                    position=None,
                    observation_ids=[],
                    position_source=None,
                    method=None,
                    life_state="unknown",
                )
            elif target and opening and i < 70:
                p.update(
                    position=[44.5, 31],
                    method="v2_last_or_next_location",
                    position_source="prior_only",
                    observation_ids=[],
                    support_ids=["target-70"],
                    identity_status="ambiguous",
                    break_before=i == 10,
                )
            elif target and flash and 6 <= i < 10:
                p.update(
                    method="v2_visible_team_group",
                    position_source="group_shared",
                    observation_ids=[f"peer-{i}"],
                    identity_status="ambiguous",
                )
            elif target and 10 < i < 70 and not first <= i <= last:
                p.update(
                    position=[x, 45],
                    method="v2_bracket",
                    position_source="interpolated",
                    observation_ids=[],
                    identity_status="ambiguous",
                    support_ids=["target-10", f"target-{first}"]
                    if i < first
                    else [f"target-{last}", "target-70"],
                )
            else:
                weak = target and flash and i == 40
                detections.append(
                    dict(
                        detection_id=oid,
                        center_plot=xy,
                        detector_score=0.65 if weak else 0.95,
                        visual_team_uid="A",
                        visual_identity_scores={u: 0.5 if weak else 0.95},
                    )
                )
                if target and kind == "return" and i == 70:
                    p["break_before"] = True
        frames.append(
            dict(
                video_ms=100 * i,
                round_uid="m-r001",
                view_valid=visible,
                players=players,
            )
        )
        observations.append(
            dict(video_ms=100 * i, view_valid=visible, detections=detections)
        )
    shared = dict(
        asset_id="video", map_uid="m", coordinate_space="plot_percent", roster=roster
    )
    raw = dict(
        **shared,
        frames=deepcopy(frames),
        observations=observations,
        avatar_diameter_px=18,
        provenance=dict(media_sha256="hash"),
    )
    routes = dict(**shared, frames=frames, provenance=dict(upstream=raw["provenance"]))
    source = dict(
        map_id="m",
        registration=dict(rect=[0, 0, 400, 400]),
        roster=roster,
        media_sha256="hash",
        avatar_diameter_px=18,
    )
    for frame in raw["frames"]:
        frame["players"][0].pop("break_before", None)
    return raw, routes, source


@pytest.mark.parametrize("kind", ["return", "opening", "flash"])
def test_preserve_measured_ends_teammates_and_boundaries(kind):
    raw, routes, source = _round(kind)
    before = deepcopy(routes)
    frozen = deepcopy(raw)
    result = repair(raw, routes, source, surface=Floor())
    start = 10 if kind == "opening" else 11
    assert result["applied_cells"] == 70 - start
    assert result["windows"][0]["status"] == "accepted"
    assert result["windows"][0]["start"] == start * 100
    assert result["windows"][0]["end"] == 6900
    assert frozen == raw
    for i, (new, old) in enumerate(
        zip(routes["frames"], before["frames"], strict=True)
    ):
        if not start <= i < 70:
            assert new == old
            continue
        assert new["players"][1:] == old["players"][1:]
        p = new["players"][0]
        assert p["identity_status"] == "ambiguous"
        assert p["observation_ids"] == [] and p["support_ids"]
        assert p["position"] and 30 <= p["position"][1] <= 31
        assert p.get("break_before") == old["players"][0].get("break_before")
        if old["players"][0]["observation_ids"]:
            assert p["rejected_observation_ids"] == old["players"][0]["observation_ids"]
    if kind == "opening":
        p = routes["frames"][55]["players"][0]
        assert 30 < p["position"][1] < 31 and "peer-70" in p["support_ids"]
    assert not repair(raw, routes, source, surface=Floor())["applied_cells"]


@pytest.mark.parametrize("kind", ["return", "opening", "flash"])
@pytest.mark.parametrize(
    "block",
    [
        "life",
        "raw_cut",
        "marked",
        "displacement",
        "peer",
        "view",
        "agent",
        "support",
        "conflict",
        "ambiguous",
        "digest",
    ],
)
def test_blocked_windows_are_atomic(kind, block):
    raw, routes, source = _round(kind)
    p = routes["frames"][30]["players"][0]
    if block == "life":
        p["life_segment_id"] = 3
    if block == "raw_cut":
        raw["frames"][30]["cut"] = True
    if block == "marked":
        p["provenance"] = dict(human_confirmed=True)
    if block == "displacement":
        raw["frames"][45]["players"][0]["verified_displacement"] = True
    if block == "peer":
        routes["frames"][30]["players"][1]["life_state"] = "dead"
    if block == "view":
        raw["observations"][33]["view_valid"] = False
    if block == "agent":
        source["roster"][0]["agent"] = "omen"
    if block == "support":
        p["support_ids"] = ["foreign"]
    if block == "conflict":
        raw["observations"][30]["detections"].append(
            dict(
                detection_id="free",
                center_plot=[60, 80],
                detector_score=0.9,
                visual_team_uid="A",
                visual_identity_scores={"target": 0.92},
            )
        )
    if block == "ambiguous":
        for f, o in zip(routes["frames"], raw["observations"], strict=True):
            if f["view_valid"]:
                pt = f["players"][1]["position"]
                f["players"][2]["position"] = pt
                o["detections"][-1]["center_plot"] = pt
    if block == "digest":
        source["media_sha256"] = "wrong"
    before = deepcopy(routes)
    assert not repair(raw, routes, source, surface=Floor())["applied_cells"]
    assert routes == before


@pytest.mark.parametrize(
    "block", ["nearby", "identity", "contact", "owner", "cut", "portrait"]
)
def test_one_off_detection_needs_overlap_and_independent_separation(block):
    raw, routes, source = _round("flash")
    if block == "nearby":
        raw["observations"][41]["detections"].append(
            dict(detection_id="second", center_plot=[45, 56], detector_score=0.5)
        )
    if block == "identity":
        raw["observations"][40]["detections"][0]["visual_identity_scores"]["target"] = (
            0.95
        )
    if block == "contact":
        routes["frames"][8]["players"][0]["observation_ids"] = []
    if block == "owner":
        routes["frames"][40]["players"][2]["support_ids"] = ["target-40"]
    if block == "cut":
        raw["frames"][9]["cut"] = True
    if block == "portrait":
        for o in raw["observations"][71:]:
            o["detections"][0]["visual_identity_scores"] = {}
    before = deepcopy(routes)
    assert not repair(raw, routes, source, surface=Floor())["applied_cells"]
    assert routes == before
