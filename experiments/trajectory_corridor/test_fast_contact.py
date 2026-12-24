"""Position-only crowd hypotheses must stay inside a single live shot."""

from copy import deepcopy

import numpy as np
import pytest

from src.vod_enrichment.trajectory_route_surface import Surface

from . import fast_contact


@pytest.fixture(autouse=True)
def registered(monkeypatch):
    surface = Surface(np.full((201, 201), 255, dtype=np.uint8))
    monkeypatch.setattr(fast_contact, "load_surface", lambda *_: surface)


def scene(cut=False):
    roster = [
        dict(player_uid=u, team_uid="A", agent=agent)
        for u, agent in (("n", "neon"), ("s", "sage"), ("o", "omen"))
    ]
    frames = []
    ticks = []
    for i in range(61):
        meta = dict(round_uid="r", video_ms=i * 50, view_valid=True)
        if cut and i == 59:
            meta.update(view_valid=False, cut=True)
        if not cut and i in (10, 30):
            meta["view_valid"] = False
        ds = []
        players = []
        for u, x in (("n", 10 + i * 0.2), ("s", 10 + i * 0.2), ("o", 18.5 + i * 0.052)):
            observed = u != "n" or i in (0, 60)
            p = dict(
                player_uid=u,
                life_state="alive",
                life_segment_id=1,
                position=None,
                identity_status="unassigned",
                observation_ids=[],
            )
            if observed or (cut and u == "n" and i in (33, 37)):
                oid = f"{i}-{u}"
                ds.append(
                    dict(
                        detection_id=oid,
                        visual_team_uid="A",
                        center_plot=[x, 40],
                        visual_identity_scores={u: 0.98},
                        detector_score=0.94,
                    )
                )
                if observed:
                    p.update(
                        position=[x, 40],
                        identity_status="assigned",
                        method="v2_track_assignment",
                        observation_ids=[oid],
                    )
            players.append(p)
        frames.append(dict(meta, players=players))
        ticks.append(dict(meta, detections=ds))
    prov = dict(media_sha256="sha", matched_replay_positions_used=False)
    src = dict(map_id="m", media_sha256="sha", map_name="split")
    raw = dict(
        map_uid="m",
        roster=roster,
        frames=deepcopy(frames),
        observations=ticks,
        provenance=prov,
    )
    for i, f in enumerate(frames):
        if 0 < i < 10 or (not cut and 30 < i < 60):
            f["players"][0].update(
                position=[10 if i < 10 else 22, 40],
                position_source="prior_only",
                identity_status="ambiguous",
            )
    route = dict(
        map_uid="m", roster=roster, frames=frames, provenance=dict(upstream=prov)
    )
    return raw, route, src


@pytest.mark.parametrize("cut", [False, True])
def test_exclusively_missing_live_samples(cut):
    inputs = scene(cut)
    before = deepcopy(inputs)
    (w,) = fast_contact.proposals(*inputs)
    assert inputs == before
    assert w["guides"] == (["s", "o"] if cut else ["s"])
    assert [p["video_ms"] for p in w["points"]] == [
        i * 50 for i in (range(10, 59) if cut else range(11, 30))
    ]
    if not cut:
        assert w["points"][-1]["position"] == pytest.approx([15.8, 40])


@pytest.mark.parametrize(
    "veto",
    [
        "raw",
        "death",
        "move",
        "cut",
        "replay",
        "teleport",
        "named",
        "protected",
        "far",
        "shared",
        "weak",
        "missing_map",
        "portal",
        "guide",
        "excluded",
    ],
)
def test_bracket_guards(veto, monkeypatch):
    raw, route, src = scene()
    fs = route["frames"]
    ticks = raw["observations"]
    if veto == "raw":
        raw["frames"][20]["players"][0]["position"] = [50, 60]
    elif veto == "death":
        raw["frames"][18]["players"][0]["life_state"] = "dead"
    elif veto == "move":
        raw["possible_visual_relocations"] = [
            dict(player_uid="n", previous_video_ms=800, video_ms=4000)
        ]
    elif veto == "cut":
        ticks[30]["cut"] = True
    elif veto == "replay":
        fs[30]["validity"] = {"broadcast_replay": True}
    elif veto == "teleport":
        fs[12]["players"][0]["method"] = "native_teleport_occluded"
    elif veto == "named":
        ticks[25]["detections"][0]["named_pov_evidence"] = {"player_uid": "n"}
    elif veto == "protected":
        fs[40]["players"][1]["verified_displacement"] = True
    elif veto == "far":
        ticks[15]["detections"].append(
            dict(
                detection_id="other",
                visual_team_uid="A",
                center_plot=[70, 80],
                visual_identity_scores={"n": 0.92},
            )
        )
    elif veto == "shared":
        fs[60]["players"][1]["observation_ids"] = ["60-n"]
    elif veto == "weak":
        ticks[60]["detections"][0]["visual_identity_scores"] = {"n": 0.12}
    elif veto == "missing_map":
        monkeypatch.setattr(fast_contact, "load_surface", lambda *_: None)
    elif veto == "portal":
        src["map_name"] = "bind"
    elif veto == "guide":
        for f in fs[11:30]:
            f["players"][1]["identity_status"] = "ambiguous"
    elif veto == "excluded":
        ticks[0]["detections"][0]["suppressed_uids"] = ["n"]
    assert not fast_contact.proposals(raw, route, src)


@pytest.mark.parametrize("veto", ["owned", "direction", "cut", "suppressed"])
def test_crossing_needs_two_independent_votes_before_cut(veto):
    raw, route, src = scene(True)
    if veto == "owned":
        route["frames"][33]["players"][1]["observation_ids"] = ["33-n"]
    elif veto == "direction":
        raw["observations"][37]["detections"][0]["center_plot"] = [16, 40]
    elif veto == "cut":
        raw["frames"][20]["cut"] = True
    else:
        raw["observations"][37]["detections"][0]["suppressed_uids"] = ["n"]
    assert not fast_contact.proposals(raw, route, src)


def test_after_cut_portrait_is_irrelevant():
    raw, r, s = scene(True)
    expected = fast_contact.proposals(raw, r, s)
    raw["observations"][60]["detections"].clear()
    r["frames"][60]["players"][0]["position"] = [60, 70]
    assert expected and fast_contact.proposals(raw, r, s) == expected


def test_native_owner_cannot_be_borrowed():
    raw, route, src = scene(True)
    raw["frames"][33]["players"][1]["observation_ids"] = ["33-n"]
    assert not fast_contact.proposals(raw, route, src)


def test_guide_teleport_is_a_barrier():
    raw, route, src = scene()
    raw["frames"][23]["players"][1]["method"] = "native_teleport_occluded"
    assert not fast_contact.proposals(raw, route, src)
