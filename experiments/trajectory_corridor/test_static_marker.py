"""A fixed decoration must not become an identity anchor inside a stack."""

from copy import deepcopy
from math import dist

import numpy as np
import pytest

from src.vod_enrichment.trajectory_route_surface import Surface

from . import static_marker as rule


def scene(monkeypatch):
    alpha = np.zeros((201, 201), dtype=np.uint8)
    alpha[30:60, 15:130] = 255
    surface = Surface(alpha)
    monkeypatch.setattr(rule, "load", lambda source, frames: surface)
    roster = [
        dict(player_uid=u, team_uid=team, agent=agent)
        for u, team, agent in (
            ("p", "A", "phoenix"),
            ("x", "A", "viper"),
            ("y", "A", "jett"),
            ("z", "B", "phoenix"),
        )
    ]
    frames, ticks = [], []
    for i in range(101):
        header = dict(round_uid="r", view_valid=True, video_ms=100 * i)
        xy = [20 + 0.06 * i, 20]
        icon = [80, 75]
        stacked = 35 <= i <= 65
        missing = 20 < i < 80 and not 45 <= i <= 55
        det = dict(
            detection_id=f"team-{i}",
            center_plot=xy,
            visual_team_uid="A",
            detector_score=0.95,
            visual_identity_scores={"p": 0.95} if not 20 < i < 80 else {},
        )
        marker = dict(
            detection_id=f"dot-{i}",
            center_plot=icon,
            visual_team_uid="B",
            detector_score=0.6,
            visual_identity_scores={"z": 0.7},
        )
        ticks.append(dict(header, detections=[det, marker]))
        players = []
        for u in ("p", "x", "y", "z"):
            p = dict(
                player_uid=u,
                life_state="alive",
                position=xy,
                position_source="tracked",
                method="v2_track_assignment",
                observation_ids=[],
            )
            if u == "p":
                if missing:
                    p.update(
                        position=None,
                        method="unsupported_identity_prior",
                        position_source=None,
                    )
                elif 45 <= i <= 55:
                    p.update(
                        position=icon,
                        observation_ids=[marker["detection_id"]],
                        identity_status="ambiguous",
                    )
                else:
                    p.update(
                        observation_ids=[det["detection_id"]],
                        identity_status="assigned",
                    )
            elif u in ("x", "y") and stacked:
                p.update(
                    observation_ids=[det["detection_id"]],
                    position_source="group_shared",
                    method="v2_visible_team_group",
                )
            players.append(p)
        frames.append(dict(header, players=players))
    origin = dict(media_sha256="hash", matched_replay_positions_used=False)
    raw = dict(
        frames=deepcopy(frames),
        observations=ticks,
        provenance=origin,
        roster=roster,
        map_uid="m",
    )
    route = dict(
        frames=frames, provenance=dict(upstream=origin), roster=roster, map_uid="m"
    )
    return raw, route, dict(media_sha256="hash", map_id="m", map_name="breeze")


def test_use_team_centres_without_transferring_observations(monkeypatch):
    args = scene(monkeypatch)
    before = deepcopy(args)
    (window,) = rule.proposals(*args)
    assert before == args
    assert window["player_uid"] == "p"
    assert [p["video_ms"] for p in window["points"]] == list(range(2100, 8000, 100))
    for p in window["points"]:
        assert dist(p["position"], [20 + 0.0006 * p["video_ms"], 20]) < 0.1


@pytest.mark.parametrize(
    "fault",
    [
        "cut",
        "raw_cut",
        "dead",
        "return",
        "confirmed",
        "guide_death",
        "replay",
        "restricted",
        "bind",
        "map",
        "surface",
        "teleport",
        "maybe_teleport",
        "guide_teleport",
        "edge",
        "valid_marker",
        "not_stationary",
        "no_before",
        "no_after",
        "named",
        "weak_left",
        "weak_right",
        "denied_anchor",
        "no_stack",
        "mixed",
        "wrong_team",
        "no_unowned",
        "ambiguous_anchor",
        "duplicate",
        "same_color",
        "single_tick",
        "no_gap",
        "displaced",
        "unrelated_gap",
        "special",
        "occluded",
        "detector_cut",
        "guide_conflict",
    ],
)
def test_reject_unsafe_estimates(monkeypatch, fault):
    raw, route, s = scene(monkeypatch)
    frames = route["frames"]
    ticks = raw["observations"]
    target = frames[50]["players"][0]
    if fault == "cut":
        frames[51]["cut"] = True
    elif fault == "raw_cut":
        raw["frames"][46]["cut"] = True
    elif fault == "dead":
        target["life_state"] = "dead"
    elif fault == "return":
        target["verified_life_return"] = True
    elif fault == "confirmed":
        raw["frames"][50]["players"][0]["provenance"] = dict(human_confirmed=True)
    elif fault == "guide_death":
        frames[40]["players"][1]["life_state"] = "dead"
    elif fault == "replay":
        frames[39]["broadcast_replay"] = True
    elif fault == "restricted":
        raw["minimap_team_uid"] = "A"
    elif fault == "bind":
        s["map_name"] = "Bind"
    elif fault == "map":
        s["map_name"] = None
    elif fault == "surface":
        monkeypatch.setattr(rule, "load", lambda *_: None)
    elif fault in ("teleport", "maybe_teleport", "guide_teleport"):
        key = (
            "possible_visual_relocations"
            if fault == "maybe_teleport"
            else "visual_relocations"
        )
        raw[key] = [
            dict(
                player_uid="x" if fault == "guide_teleport" else "p",
                previous_video_ms=7600,
                video_ms=8100,
            )
        ]
    elif fault == "edge":
        frames[20]["players"][0]["position"] = None
    elif fault == "valid_marker":
        target["identity_status"] = "assigned"
    elif fault == "not_stationary":
        target["position"] = [80, 81]
    elif fault in ("no_before", "no_after"):
        for t in ticks[:20] if fault == "no_before" else ticks[81:]:
            t["detections"].pop()
    elif fault == "named":
        ticks[32]["detections"][0]["named_pov_evidence"] = dict(player_uid="p")
    elif fault in ("weak_left", "weak_right", "ambiguous_anchor"):
        for t in ticks[:21] if fault != "weak_right" else ticks[80:]:
            t["detections"][0]["visual_identity_scores"] = (
                {"p": 0.8, "x": 0.8} if fault == "ambiguous_anchor" else {}
            )
    elif fault == "denied_anchor":
        ticks[20]["detections"][0]["suppressed_uids"] = ["p"]
    elif fault == "no_stack":
        for f in frames:
            f["players"][2]["observation_ids"] = []
    elif fault == "mixed":
        for t in ticks[35:66]:
            t["detections"][0]["suppressed_uids"] = ["x"]
    elif fault == "wrong_team":
        for t in ticks[35:66]:
            t["detections"][0]["visual_team_uid"] = "B"
    elif fault == "no_unowned":
        for i in range(21, 80):
            frames[i]["players"][1]["observation_ids"] = [f"team-{i}"]
    elif fault == "duplicate":
        ticks[1]["detections"][1]["detection_id"] = "dot-50"
    elif fault in ("same_color", "single_tick"):
        for t in ticks[45:56]:
            if fault == "same_color" or t["video_ms"] != 5000:
                t["detections"][1]["visual_team_uid"] = "A"
    elif fault == "no_gap":
        for f in frames[21:45]:
            f["players"][0]["method"] = "v2_bracket"
    elif fault == "displaced":
        target["verified_displacement"] = True
    elif fault == "unrelated_gap":
        frames[36]["players"][0]["method"] = "native_teleport_occluded"
    elif fault == "special":
        ticks[49]["detections"][1]["native_arc_evidence"] = dict(team_uid="B")
    elif fault == "occluded":
        frames[60]["view_valid"] = False
    elif fault == "detector_cut":
        ticks[50]["cut"] = True
    elif fault == "guide_conflict":
        for f in frames[35:66]:
            f["players"][1]["identity_conflict"] = True
    assert not rule.proposals(raw, route, s)
