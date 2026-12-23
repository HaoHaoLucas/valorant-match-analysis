"""Frozen observer examples of distant prior excursions and weak opening tracks."""

from copy import deepcopy

import pytest

from .prior_reentry import proposals


def capture(*, opening=False, short=False):
    roster = [dict(player_uid=u, team_uid="A", agent="sova") for u in ("p", "q")]
    origin = dict(media_sha256="abc", matched_replay_positions_used=False)
    frames = []
    ticks = []
    for i in range(55):
        stamp = dict(round_uid="m-r001", video_ms=80 * i, view_valid=True)
        end = 22 if short else 40
        far = (0 if opening else 10) <= i < end
        xy = [20 + i / 10, 50]
        players = []
        boxes = []
        for uid in ("p", "q"):
            did = f"{uid}-{i}"
            stale = uid == "p" and far
            center = xy if uid == "p" else [xy[0], 51]
            players.append(
                dict(
                    player_uid=uid,
                    position=[80, 70] if stale else center,
                    position_source="prior_only" if stale else "observed",
                    method="v2_last_or_next_location"
                    if stale
                    else "v2_track_assignment",
                    identity_status="ambiguous" if stale else "assigned",
                    life_state="alive",
                    observation_ids=[] if stale else [did],
                )
            )
            if not stale or opening:
                boxes.append(
                    dict(
                        detection_id=did,
                        center_plot=center,
                        visual_team_uid="A",
                        detector_score=0.8,
                        visual_identity_scores={uid: 0.08 if stale else 0.95},
                    )
                )
        ticks.append(dict(stamp, detections=boxes))
        frames.append(dict(stamp, players=players))
    route = dict(
        map_uid="m", roster=roster, frames=frames, provenance=dict(upstream=origin)
    )
    raw = dict(
        map_uid="m",
        roster=roster,
        frames=deepcopy(frames),
        provenance=origin,
        observations=ticks,
    )
    return (
        raw,
        route,
        dict(map_name="ascent", map_id="m", roster=roster, media_sha256="abc"),
    )


@pytest.mark.parametrize("kind", ["short", "long", "opening"])
def test_native_positions_only(kind):
    args = capture(opening=kind == "opening", short=kind == "short")
    original = deepcopy(args)
    (proposal,) = proposals(*args)
    assert original == args
    assert proposal["player_uid"] == "p"
    assert proposal["guide"] == (None if kind == "short" else "q")
    assert [p["video_ms"] for p in proposal["points"]] == list(
        range(0 if kind == "opening" else 800, 1760 if kind == "short" else 3200, 80)
    )
    assert all(
        19 <= p["position"][0] <= 25 and 49 <= p["position"][1] <= 52
        for p in proposal["points"]
    )


@pytest.mark.parametrize("opening", [True, False])
@pytest.mark.parametrize(
    "fault",
    [
        "cut",
        "dead",
        "life",
        "warp",
        "guide",
        "protected",
        "post",
        "pov",
        "bind",
        "scope",
        "suppression",
        "blind",
    ],
)
def test_reject_unsafe_windows(opening, fault):
    raw, route, source = capture(opening=opening)
    p = route["frames"][20]["players"][0]
    if fault == "cut":
        route["frames"][20]["cut"] = True
        raw["frames"][20]["cut"] = True
    elif fault == "dead":
        p["life_state"] = "dead"
    elif fault == "life":
        p["life_segment_id"] = 2
        route["frames"][21]["players"][0]["life_segment_id"] = 3
    elif fault in ("warp", "guide"):
        raw["possible_visual_relocations"] = [
            dict(
                player_uid="p" if fault == "warp" else "q",
                previous_video_ms=1000,
                video_ms=8000,
            )
        ]
    elif fault == "protected":
        p["provenance"] = dict(human_confirmed=True)
    elif fault == "post":
        for tick in raw["observations"][40:]:
            tick["detections"][0]["named_pov_evidence"] = dict(player_uid="q")
    elif fault == "pov":
        raw["observations"][15]["detections"][0]["named_pov_evidence"] = dict(
            player_uid="p"
        )
    elif fault == "bind":
        source["map_name"] = "bind"
    elif fault == "scope":
        raw["minimap_team_uid"] = "A"
        with pytest.raises(ValueError, match="full observer"):
            proposals(raw, route, source)
        return
    elif fault == "suppression":
        for tick in raw["observations"][:40]:
            tick["detections"][0]["suppressed_uids"] = ["p"]
    elif fault == "blind":
        for tick in raw["observations"][:40]:
            tick["detections"][0]["visual_identity_scores"] = {}
    assert not proposals(raw, route, source)


def test_teleport_needs_independent_evidence():
    args = capture()
    args[0]["roster"][0]["agent"] = "yoru"
    assert not proposals(*args)


def test_repeated_alternative_track_is_ambiguous():
    raw, route, source = capture(opening=True)
    for tick in raw["observations"][:40]:
        d = tick["detections"][0]
        tick["detections"].append(
            dict(d, detection_id="other-" + d["detection_id"], center_plot=[22, 54])
        )
    assert not proposals(raw, route, source)


@pytest.mark.parametrize("opening", [True, False])
def test_detector_only_cut_rejects(opening):
    args = capture(opening=opening)
    args[0]["observations"][20]["cut"] = True
    assert not proposals(*args)
