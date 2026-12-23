"""Opening estimates need a confirmed separation and one supported companion."""

from copy import deepcopy

import pytest

from .opening_bootstrap import proposals


def capture(*, two=False):
    roster = [
        dict(player_uid=u, team_uid="A", agent=a)
        for u, a in [("target", "sage"), ("peer", "sova"), ("other", "fade")]
    ]
    frames = []
    ticks = []
    for i in range(23):
        players = []
        ds = []
        for p in roster:
            u = p["player_uid"]
            pos = [25 + i / 10, 30]
            if u == "other" and not two:
                pos = [60, 80]
            if u == "target":
                pos = [28, 31] if i >= 18 else None
            observed = pos is not None and (u != "target" or i >= 20)
            did = f"{u}-{i}"
            if observed:
                ds.append(
                    dict(
                        detection_id=did,
                        center_plot=pos,
                        visual_team_uid="A",
                        detector_score=0.95,
                        visual_identity_scores={u: 0.92},
                    )
                )
            players.append(
                dict(
                    player_uid=u,
                    life_state="alive",
                    life_segment_id=1,
                    position=pos,
                    method="v2_track_assignment" if observed else None,
                    identity_status="assigned" if observed else "unassigned",
                    observation_ids=[did] if observed else [],
                )
            )
        f = dict(round_uid="round", video_ms=1000 + i * 50, view_valid=True)
        frames.append(dict(f, players=players))
        ticks.append(dict(f, detections=ds))
    prov = dict(media_sha256="video", matched_replay_positions_used=False)
    raw = dict(
        map_uid="m",
        roster=roster,
        frames=deepcopy(frames),
        observations=ticks,
        provenance=prov,
    )
    route = dict(
        map_uid="m", roster=roster, frames=frames, provenance=dict(upstream=prov)
    )
    src = dict(map_id="m", map_name="lotus", media_sha256="video")
    return raw, route, src


def test_only_leading_empty_positions_on_live_frames():
    raw, route, src = capture()
    for data in (raw, route):
        data["frames"][2]["view_valid"] = False
    before = deepcopy((raw, route, src))
    (proposal,) = proposals(raw, route, src)
    assert (raw, route, src) == before
    assert (proposal["player_uid"], proposal["guide"]) == ("target", "peer")
    assert proposal["points"] == [
        dict(video_ms=f["video_ms"], position=f["players"][1]["position"])
        for f in route["frames"][:18]
        if f["view_valid"]
    ]


def test_unique_companion_or_explicit_group_required():
    raw, route, src = capture(two=True)
    assert not proposals(raw, route, src)
    p = route["frames"][18]["players"][0]
    p.update(
        method="v2_visible_team_group",
        identity_candidates=["target", "other"],
        observation_ids=["other-18"],
    )
    (window,) = proposals(raw, route, src)
    assert window["guide"] == "other"


@pytest.mark.parametrize("field", ["visual_relocations", "possible_visual_relocations"])
@pytest.mark.parametrize("uid", ["target", "peer"])
def test_landing_after_the_window_still_blocks_recovery(field, uid):
    raw, route, src = capture()
    raw[field] = [dict(player_uid=uid, previous_video_ms=1650, video_ms=2090)]
    assert not proposals(raw, route, src)


@pytest.mark.parametrize(
    "bad",
    [
        "interior",
        "native",
        "human",
        "verified",
        "dead",
        "respawn",
        "cut",
        "nonlive",
        "time_gap",
        "teleporter",
        "bind",
        "partial",
        "jump",
        "unknown",
        "missing",
        "duplicate",
        "excluded",
        "wrong_team",
        "weak",
        "peer_weak",
        "distant",
        "conflict",
        "tick_cut",
        "wrong_pov",
        "peer_excluded",
    ],
)
def test_abstain(bad):
    raw, route, src = capture()
    fs = route["frames"]
    ticks = raw["observations"]
    target = fs[5]["players"][0]
    if bad == "interior":
        fs[0]["players"][0]["position"] = [25, 30]
    elif bad == "native":
        raw["frames"][1]["players"][0]["position"] = [22, 22]
    elif bad == "human":
        target["provenance"] = dict(human_confirmed=True)
    elif bad == "verified":
        raw["frames"][3]["players"][1]["verified_displacement"] = True
    elif bad == "dead":
        target["life_state"] = "dead"
    elif bad == "respawn":
        target["life_segment_id"] = 2
    elif bad == "cut":
        fs[3]["cut"] = True
    elif bad == "nonlive":
        fs[3]["broadcast_replay"] = True
    elif bad == "time_gap":
        for stream in (fs, raw["frames"], ticks):
            for frame in stream[4:]:
                frame["video_ms"] += 100
    elif bad == "teleporter":
        raw["roster"][0]["agent"] = "omen"
    elif bad == "bind":
        src["map_name"] = "Bind"
    elif bad == "partial":
        raw["minimap_team_uid"] = "A"
    elif bad == "jump":
        fs[3]["players"][1]["position"] = [60, 40]
    elif bad == "unknown":
        fs[4]["players"][0]["life_state"] = "outside"
    elif bad == "missing":
        fs[3]["players"][1]["position"] = None
    elif bad == "duplicate":
        ticks[21]["detections"][0]["detection_id"] = "target-20"
    elif bad == "excluded":
        for tick in ticks[20:]:
            tick["detections"][0]["suppressed_uids"] = ["target"]
    elif bad == "wrong_team":
        raw["roster"][1]["team_uid"] = "B"
    elif bad == "weak":
        for tick in ticks[20:]:
            tick["detections"][0]["visual_identity_scores"]["target"] = 0.4
    elif bad == "peer_weak":
        for tick in ticks[:18]:
            tick["detections"][0]["visual_identity_scores"]["peer"] = 0.05
    elif bad == "distant":
        fs[18]["players"][0]["position"] = [45, 45]
    elif bad == "conflict":
        ticks[3]["detections"][1]["visual_identity_scores"]["target"] = 0.9
    elif bad == "tick_cut":
        ticks[3]["cut"] = True
    elif bad == "wrong_pov":
        for tick in ticks[20:]:
            tick["detections"][0]["named_pov_evidence"] = dict(player_uid="peer")
    elif bad == "peer_excluded":
        for tick in ticks[:18]:
            tick["detections"][0]["pov_uids"] = ["other"]
    assert not proposals(raw, route, src)


def test_group_contact_cannot_override_exclusion():
    raw, route, src = capture()
    route["frames"][18]["players"][0].update(
        method="v2_visible_team_group",
        identity_candidates=["target", "peer"],
        observation_ids=["peer-18"],
    )
    assert proposals(raw, route, src)
    raw["observations"][18]["detections"][0]["suppressed_uids"] = ["target"]
    assert not proposals(raw, route, src)


def test_confirmation_must_be_independent():
    raw, route, src = capture()
    for frame in route["frames"][20:]:
        frame["players"][1]["observation_ids"] = frame["players"][0]["observation_ids"]
    assert not proposals(raw, route, src)


def test_detector_cut_before_confirmation():
    raw, route, src = capture()
    raw["observations"][19]["cut"] = True
    assert not proposals(raw, route, src)


def test_duplicate_native_player():
    raw, route, src = capture()
    native = raw["frames"][3]["players"]
    native.append(native[0])
    with pytest.raises(ValueError, match="native roster"):
        proposals(raw, route, src)
