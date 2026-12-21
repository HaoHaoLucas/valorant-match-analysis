"""Two measured flanks can refute an entire chain of weak assignments."""

from copy import deepcopy

import pytest

from src.vod_enrichment.trajectory_disputed_chain import _connect, repair
from test_trajectory_sustained import example, Floor


def chain():
    raw, route, src = example()
    frames = []
    observations = []
    for i in range(61):
        frame = deepcopy(route["frames"][0])
        frame["video_ms"] = i * 100
        frames.append(frame)
        target, peer, other = frame["players"]
        for pl in [peer, other]:
            pl.update(position=None, observation_ids=[])
        bad = 10 <= i <= 50
        xy = [20 + i * 0.15, 30]
        old = [65 + 0.2 * i, 65] if bad else xy
        oid = f"obs-{i}"
        target.update(position=old, observation_ids=[oid], break_before=i in (10, 51))
        box = dict(
            detection_id=oid,
            center_plot=old,
            detector_score=0.9,
            visual_identity_scores={"target": 0.1 if bad else 0.95},
            visual_team_uid="A",
        )
        boxes = [box]
        if bad:
            boxes.append(
                dict(
                    box,
                    detection_id=f"free-{i}",
                    center_plot=xy,
                    visual_identity_scores={"target": 0.9},
                )
            )
        observations.append(dict(video_ms=i * 100, detections=boxes, view_valid=True))
    route["frames"] = frames
    raw.update(frames=deepcopy(frames), observations=observations)
    for f in raw["frames"]:
        f["players"][0]["break_before"] = False
    return raw, route, src


def test_replaces_entire_chain_without_claiming_new_observations():
    raw, route, src = chain()
    before = deepcopy(route)
    copy = deepcopy(raw)
    report = repair(raw, route, src, surface=Floor())
    assert report["applied_cells"] == 41
    assert report["windows"][0]["identity_witnesses"] == 41
    assert raw == copy
    for i, f in enumerate(route["frames"]):
        prev = before["frames"][i]
        if not 10 <= i <= 50:
            assert f == prev
            continue
        assert f["players"][1:] == prev["players"][1:]
        p = f["players"][0]
        assert p["identity_status"] == "ambiguous"
        assert p["position_source"] == "extrapolated"
        assert p["break_before"] == (i == 10)
        assert p["observation_ids"] == []
        assert p["rejected_observation_ids"] == [f"obs-{i}"]
        assert f"free-{i}" in p["support_ids"]
        assert p["position"][1] == 30
    assert not repair(raw, route, src, surface=Floor())["applied_cells"]


@pytest.mark.parametrize(
    "reason",
    [
        "human",
        "life",
        "movement",
        "raw_cut",
        "raw_break",
        "prior_stage",
        "identity",
        "old_strong",
        "unconfirmed",
        "foreign",
        "gap",
        "missing",
        "claimed",
        "named",
        "other_video",
        "single_side",
        "yoru",
        "stale_support",
    ],
)
def test_rejects_unsafe_or_disputed_chain(reason):
    raw, route, src = chain()
    fs = route["frames"]
    p = fs[26]["players"][0]
    obs = raw["observations"]
    if reason == "human":
        p["provenance"] = {"human_confirmed": True}
    elif reason == "life":
        p["life_segment_id"] = 2
    elif reason == "movement":
        raw["frames"][26]["players"][0]["verified_displacement"] = True
    elif reason == "raw_cut":
        raw["frames"][26]["cut"] = True
    elif reason == "raw_break":
        raw["frames"][26]["players"][0]["break_before"] = True
    elif reason in ("prior_stage", "claimed"):
        field = (
            "rejected_observation_ids"
            if reason == "prior_stage"
            else "identity_support_ids"
        )
        fs[-1]["players"][1][field] = [f"free-{i}" for i in range(10, 51)]
    elif reason == "identity":
        p["identity_conflict"] = True
    elif reason == "old_strong":
        obs[26]["detections"][0]["visual_identity_scores"] = {"target": 0.99}
    elif reason == "unconfirmed":
        for o in obs[10:51]:
            o["detections"][1]["visual_identity_scores"] = {}
    elif reason == "foreign":
        fs[-1]["players"][1]["identity_support_ids"] = ["obs-26"]
    elif reason == "gap":
        for o in obs[14:36]:
            o["detections"].pop()
    elif reason == "missing":
        p["position"] = None
    elif reason == "named":
        obs[26]["detections"][1]["named_pov_evidence"] = {"player_uid": "target"}
    elif reason == "other_video":
        src["media_sha256"] = "mismatch"
    elif reason == "single_side":
        fs[51]["players"][0]["break_before"] = False
    elif reason == "yoru":
        route["roster"][0]["agent"] = "yoru"
    elif reason == "stale_support":
        fs[-1]["players"][0]["support_ids"] = ["obs-26"]
    before = deepcopy(route)
    assert repair(raw, route, src, surface=Floor())["applied_cells"] == 0
    assert route == before


def test_tied_distant_forks_do_not_choose_by_detection_order():
    rows = [(0, [0, 0], [], 0)]
    ticks = list(range(100, 2000, 100))
    for t in ticks:
        offset = min(t, 2000 - t) * 0.006
        rows.extend((t, [0, sign * offset], [str(sign)], 1) for sign in (-1, 1))
    rows.append((2000, [0, 0], [], 0))
    assert _connect(rows, ticks) is None
