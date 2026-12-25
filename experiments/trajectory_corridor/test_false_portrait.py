"""Reject ambiguous mirror replacements and real competing portal sightings."""

from copy import deepcopy

import numpy as np
import pytest

from src.vod_enrichment.trajectory_route_surface import Surface

from . import false_portrait, portal_return


@pytest.fixture(autouse=True)
def _map(monkeypatch):
    alpha = np.full((201, 201), 255, dtype=np.uint8)
    alpha[:, :12] = 0
    monkeypatch.setattr(false_portrait, "load", lambda *args: Surface(alpha))


def _box(oid, xy, u, team):
    return dict(
        detection_id=oid,
        center_plot=xy,
        visual_team_uid=team,
        detector_score=0.96,
        visual_identity_scores={u: 0.95} if u else {},
    )


def _scene(portal=False):
    agents = (
        {"p": "yoru"}
        if portal
        else dict(p="neon", m="neon", g="sage", h="omen", j="sova", k="viper")
    )
    roster = [
        dict(player_uid=u, team_uid="B" if u == "m" else "A", agent=agent)
        for u, agent in agents.items()
    ]
    frames, ticks, originals = [], [], []
    for i in range(61 if portal else 41):
        stamp = dict(video_ms=100 * i, view_valid=portal or i < 40, round_uid="round")
        players, detections = [], []
        for n, r in enumerate(roster):
            u = r["player_uid"]
            if u == "p" and not portal:
                players.append(
                    dict(
                        player_uid=u,
                        life_state="alive",
                        position=None,
                        observation_ids=[],
                        method="unsupported_identity_prior",
                    )
                )
                continue
            xy = [20 + i / 10, 20] if u == "g" else [40 + 5 * n, 60]
            if u == "p":
                xy = [15, 30] if i <= 20 else [60, 30]
            oid = f"{u}-{i}"
            players.append(
                dict(
                    player_uid=u,
                    life_state="alive",
                    position=xy,
                    observation_ids=[oid],
                    method="v2_track_assignment",
                    identity_status="assigned",
                    position_source="observed",
                )
            )
            detections.append(_box(oid, xy, u, r["team_uid"]))
        originals.append(dict(stamp, players=deepcopy(players)))
        p = players[0]
        if portal:
            if i < 20 or i > 35:
                detections.append(_box(f"static-{i}", [2, 2], None, "A"))
            if i == 26:
                detections.append(
                    dict(
                        _box("extra", [2, 2], "p", "A"),
                        native_portrait_evidence={"similarity": 0.97},
                    )
                )
            if 20 < i < 35:
                p.update(
                    position=[15, 30],
                    position_source="prior_only",
                    identity_status="ambiguous",
                    method="v2_last_or_next_location",
                    observation_ids=[],
                )
            if i == 35:
                p.update(
                    break_before=True, boundary_reason="unsupported_prior_reacquisition"
                )
        else:
            if 4 <= i <= 22:
                p.update(
                    position=players[1]["position"],
                    position_source="prior_only",
                    identity_status="ambiguous",
                    method="v2_last_or_next_location",
                )
            if 6 <= i <= 20:
                oid = f"disputed-{i}"
                p.update(
                    observation_ids=[oid],
                    method="v2_track_assignment",
                    identity_status="assigned",
                    position_source="observed",
                )
                detections.append(_box(oid, p["position"], "m", "B"))
            if i == 22:
                d = _box("anchor", [20 + i / 10, 21], "p", "A")
                detections.append(d)
                originals[-1]["players"][0].update(
                    position=d["center_plot"],
                    observation_ids=["anchor"],
                    identity_status="assigned",
                    position_source="observed",
                )
            if 9 <= i <= 15 or 30 <= i <= 36:
                detections.append(_box(f"free-{i}", [20 + i / 10, 21], "p", "A"))
        frames.append(dict(stamp, players=players))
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


def test_mirror_collision_is_a_spatial_estimate_only():
    args = _scene()
    before = deepcopy(args)
    (proposal,) = false_portrait.proposals(*args)
    assert before == args
    assert proposal["guide"] == "g"
    assert proposal["reason"] == "opening_mirror_collision"
    assert proposal["points"] == [
        dict(video_ms=i * 100, position=[20 + i / 10, 20]) for i in range(40)
    ]


def test_supplementary_static_decoy_does_not_delay_the_jump():
    args = _scene(portal=True)
    before = deepcopy(args)
    assert not portal_return.proposals(*args)
    (proposal,) = false_portrait.proposals(*args)
    assert args == before
    assert proposal["reason"] == "arrival_with_static_decoy"
    assert [p["video_ms"] for p in proposal["points"] if p.get("break_before")] == [
        2100
    ]
    assert [p["position"] for p in proposal["points"]] == [[60, 30]] * 14


@pytest.mark.parametrize("portal", [True, False])
@pytest.mark.parametrize(
    "fault",
    [
        "bind",
        "partial",
        "cut",
        "tick_cut",
        "death",
        "protected",
        "relocation",
        "pov",
        "native_gap",
    ],
)
def test_existing_exclusions_are_preserved(portal, fault):
    raw, route, source = _scene(portal)
    i = 26 if portal else 11
    if fault == "bind":
        source["map_name"] = "bind"
    elif fault == "partial":
        raw["minimap_team_uid"] = "A"
    elif fault == "cut":
        route["frames"][i]["cut"] = True
    elif fault == "tick_cut":
        raw["observations"][i]["cut"] = True
    elif fault == "death":
        raw["frames"][i]["players"][0]["life_state"] = "dead"
    elif fault == "protected":
        route["frames"][i]["players"][0]["verified_displacement"] = True
    elif fault == "relocation":
        raw["possible_visual_relocations"] = [dict(player_uid="p", video_ms=100 * i)]
    elif fault == "pov":
        raw["observations"][i]["detections"][0]["named_pov_evidence"] = dict(
            player_uid="p"
        )
    elif fault == "native_gap":
        raw["frames"][i]["players"][0]["method"] = "native_teleport_occluded"
    assert not false_portrait.proposals(raw, route, source)


@pytest.mark.parametrize(
    "fault",
    [
        "no_anchor",
        "anchor_denied",
        "anchor_claimed",
        "orphan",
        "unrelated",
        "other_color",
        "absent",
        "competing",
        "weak",
        "duplicate",
        "ambiguous",
        "guide_break",
        "distant",
    ],
)
def test_mirror_requires_independent_agreement(fault):
    raw, route, source = _scene()
    fs = route["frames"]
    ticks = raw["observations"]
    if fault == "no_anchor":
        raw["frames"][22]["players"][0].update(position=None, observation_ids=[])
    elif fault == "anchor_denied":
        ticks[22]["detections"][-1]["suppressed_uids"] = ["p"]
    elif fault == "anchor_claimed":
        fs[22]["players"][3]["observation_ids"] = ["anchor"]
    elif fault == "orphan":
        raw["frames"][5]["players"][0].update(
            position=[10, 10], observation_ids=["orphan"]
        )
    elif fault == "unrelated":
        raw["roster"][1]["agent"] = "sage"
    elif fault == "other_color":
        for i in range(6, 21):
            next(
                d
                for d in ticks[i]["detections"]
                if d["detection_id"] == f"disputed-{i}"
            )["visual_team_uid"] = "A"
    elif fault == "absent":
        for f in fs[15:22]:
            f["players"][4]["observation_ids"] = []
    elif fault == "competing":
        ticks[8]["detections"].append(_box("rival", [50, 30], "p", "A"))
    elif fault == "weak":
        for i in range(30, 37):
            ticks[i]["detections"][-1]["visual_identity_scores"] = {"p": 0.02}
    elif fault == "duplicate":
        ticks[10]["detections"][-1]["detection_id"] = "free-11"
    elif fault == "ambiguous":
        for f, t in zip(fs, ticks):
            f["players"][3]["position"] = t["detections"][2]["center_plot"] = f[
                "players"
            ][2]["position"]
    elif fault == "guide_break":
        fs[13]["players"][2]["break_before"] = True
    elif fault == "distant":
        fs[11]["players"][1]["position"] = [80, 30]
    assert not false_portrait.proposals(raw, route, source)


@pytest.mark.parametrize(
    "fault",
    [
        "ordinary",
        "missing_before",
        "missing_after",
        "on_surface",
        "claimed",
        "denied",
        "no_vote",
        "unowned",
        "weak",
        "ambiguous",
        "shared",
        "unclear",
    ],
)
def test_only_an_unclaimed_persistent_supplementary_match_can_be_ignored(fault):
    raw, route, source = _scene(portal=True)
    ticks = raw["observations"]
    extra = ticks[26]["detections"][-1]
    if fault == "ordinary":
        extra.pop("native_portrait_evidence")
    elif fault in {"missing_before", "missing_after"}:
        for t in ticks[:20] if fault == "missing_before" else ticks[36:]:
            t["detections"].pop()
    elif fault == "on_surface":
        for t in ticks:
            if len(t["detections"]) == 2:
                t["detections"][-1]["center_plot"] = [8, 8]
    elif fault == "claimed":
        route["frames"][26]["players"][0]["observation_ids"] = ["extra"]
    elif fault == "denied":
        extra["suppressed_uids"] = ["p"]
    elif fault == "no_vote":
        ticks[26]["detections"].pop()
    elif fault == "unowned":
        raw["frames"][28]["players"][0]["identity_status"] = "ambiguous"
    elif fault == "weak":
        ticks[22]["detections"][0]["detector_score"] = 0.5
    elif fault == "ambiguous":
        ticks[26]["detections"].append(_box("second", [20, 30], "p", "A"))
    elif fault == "shared":
        extra["shared_uids"] = ["p"]
    elif fault == "unclear":
        extra["native_arc_evidence"] = {"team_uid": "A"}
    assert not false_portrait.proposals(raw, route, source)


@pytest.mark.parametrize("denied", [True, False])
def test_no_denied_or_duplicated_guide_observation(denied):
    raw, route, source = _scene()
    if denied:
        raw["observations"][11]["detections"][1]["suppressed_uids"] = ["g"]
    else:
        raw["frames"][11]["players"][5]["observation_ids"] = ["g-11"]
    assert not false_portrait.proposals(raw, route, source)
