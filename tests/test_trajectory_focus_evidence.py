"""Synthetic native-PTS observer video, registered portraits and roster slots."""

import sys
from contextlib import nullcontext
from copy import deepcopy
from fractions import Fraction
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from src.vod_enrichment import trajectory_focus_evidence as focus
from src.vod_enrichment.rings import name_template
from src.vod_enrichment.trajectory_focus_windows import focus_windows
from src.vod_enrichment.trajectory_observer_index import ObserverIndex
from src.vod_enrichment.trajectory_v2 import detection_eligibility


def scene(count=7, step=100):
    agents = (
        "sage",
        "neon",
        "fade",
        "omen",
        "jett",
        "sage",
        "viper",
        "skye",
        "clove",
        "yoru",
    )
    roster = [
        dict(player_uid=f"p{i}", team_uid="A" if i < 5 else "B", agent=a)
        for i, a in enumerate(agents)
    ]
    registration = dict(
        rect=[0, 0, 400, 400], homography=[[0.25, 0, 0], [0, 0.25, 0], [0, 0, 1]]
    )
    im = np.full((1080, 1920, 3), 65, np.uint8)
    names = []
    for i in range(10):
        x = 83 if i < 5 else 1670
        cv2.putText(
            im,
            f"Member {i}",
            (x + 3, 576 + 106 * (i % 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )
        names.append(name_template(im, i // 5, i % 5))
    im[[550, 639], 78:318] = [166, 214, 229]
    cv2.circle(im, (80, 80), 8, (245, 245, 245), 2)
    shared = dict(
        roster=roster, asset_id="clip", map_uid="map", coordinate_space="plot_percent"
    )
    raw = dict(
        shared,
        frames=[],
        observations=[],
        provenance=dict(media_sha256="s"),
        avatar_diameter_px=16,
    )
    baseline = dict(shared, frames=[], provenance=dict(upstream=dict(media_sha256="s")))
    source = dict(
        roster=roster,
        map_id="map",
        registration=registration,
        avatar_diameter_px=16,
        media_sha256="s",
        media_path="synthetic",
        name_templates=names,
    )
    for i in range(count):
        t = i * step
        frame = dict(round_uid="r", video_ms=t, view_valid=True, validity={})
        dets = []
        for j, (uid, x, y) in enumerate(
            (("p5", 80, 80), ("p1", 188, 100), ("p0", 280, 240))
        ):
            scores = {uid: 0.97}
            dets.append(
                dict(
                    detection_id=f"{t}/{j}",
                    center_px=[x, y],
                    center_plot=[x / 4, y / 4],
                    detector_score=0.93,
                    identity_scores=dict(scores),
                    visual_identity_scores=dict(scores),
                    visual_team_uid="B" if uid == "p5" else "A",
                )
            )
        tick = dict(
            deepcopy(frame), segment_id=1, roi_px=registration["rect"], detections=dets
        )
        raw["observations"].append(tick)
        players = [
            dict(
                player_uid=p["player_uid"],
                life_state="alive",
                life_segment_id=0,
                observation_ids=[],
                position=None,
                position_source=None,
            )
            for p in roster
        ]
        raw["frames"].append(dict(deepcopy(frame), players=deepcopy(players)))
        for k, j in ((0, 0 if i < 3 else 2), (5, 0), (1, 1)):
            players[k].update(
                position=dets[j]["center_plot"],
                observation_ids=[dets[j]["detection_id"]],
                position_source="group_shared" if k == 0 and j == 0 else "observed",
            )
        baseline["frames"].append(dict(frame, players=players))
    return raw, baseline, source, im


def play(inputs, *, frames=None, digest="s"):
    raw, base, source, image = inputs
    if frames is None:
        frames = {o["video_ms"]: image for o in raw["observations"]}
    stream = SimpleNamespace(time_base=Fraction(1, 1000))

    def decode(s):
        assert stream is s
        for t, pic in frames.items():
            yield SimpleNamespace(
                pts=t,
                width=pic.shape[1],
                height=pic.shape[0],
                to_ndarray=lambda format, p=pic: p,
            )

    video = SimpleNamespace(
        streams=SimpleNamespace(video=[stream]),
        decode=decode,
        seek=lambda *a, **kw: None,
    )
    with (
        patch.dict(
            sys.modules, {"av": SimpleNamespace(open=lambda file: nullcontext(video))}
        ),
        patch.object(focus, "media_sha256", return_value=digest),
    ):
        return focus.verify_focus(raw, base, source)


def test_registered_focus_is_exclusive_and_keeps_raw_life_and_positions():
    inputs = scene()
    raw, baseline, source, _ = inputs
    initial = deepcopy(baseline)
    native = deepcopy(raw["frames"])
    result = play(inputs)
    assert len(result["bindings"]) == 7
    assert baseline == initial and raw["frames"] == native
    assert all(
        h["strong"] and len(set(h["supporting_times"])) == 2 for h in result["bindings"]
    )
    for o in raw["observations"]:
        chosen, other, rival = o["detections"]
        assert chosen["visual_identity_scores"] == {"p0": 1.0}
        assert chosen["named_pov_evidence"]["video_ms"] == o["video_ms"]
        assert chosen["visual_team_uid"] == "A" and "p0" not in rival["identity_scores"]
        assert other["identity_scores"] == {"p1": 0.97}
        allowed = detection_eligibility(o, [p["player_uid"] for p in source["roster"]])
        assert allowed[chosen["detection_id"]] == {"p0"}
        assert "p0" not in allowed[rival["detection_id"]]


@pytest.mark.parametrize(
    "case",
    [
        "raw_cut",
        "route_cut",
        "other_card",
        "replay",
        "life",
        "dead",
        "human",
        "pov",
        "segment",
        "omitted_pts",
        "shifted_pts",
        "invalid_layout",
        "unknown_segment",
        "relocation",
    ],
)
def test_evidence_cannot_bridge_a_boundary(case):
    inputs = scene()
    raw, baseline, _, im = inputs
    frames = {o["video_ms"]: im for o in raw["observations"]}
    tick = raw["observations"][3]
    f = baseline["frames"][3]
    if case == "raw_cut":
        raw["frames"][3]["cut"] = True
    if case == "route_cut":
        f["cut"] = True
    if case == "other_card":
        other = im.copy()
        other[[550, 639], 78:318] = 65
        other[[656, 745], 78:318] = [166, 214, 229]
        frames[300] = other
    if case == "replay":
        f["validity"]["broadcast_replay"] = True
    if case == "life":
        f["players"][0]["life_segment_id"] = 2
    if case == "dead":
        f["players"][0]["life_state"] = "dead"
    if case == "human":
        f["players"][5]["provenance"] = dict(human_confirmed=True)
    if case == "pov":
        tick["detections"][1]["pov_uids"] = ["p1"]
    if case == "segment":
        tick["segment_id"] = 2
    if case == "omitted_pts":
        del frames[300]
    if case == "shifted_pts":
        frames = {t + 1: pic for t, pic in frames.items()}
    if case == "invalid_layout":
        tick["validity"]["layout_valid"] = False
    if case == "unknown_segment":
        tick.pop("segment_id")
    if case == "relocation":
        f["players"][0]["verified_displacement"] = True
    before = deepcopy(raw)
    assert not play(inputs, frames=frames)["bindings"]
    assert before == raw


@pytest.mark.parametrize(
    "case",
    [
        "missing_name",
        "wrong_hud",
        "two_cards",
        "two_rings",
        "overlap",
        "wrong_roi",
        "weak_detection",
        "wrong_agent",
        "protected",
        "stale_center",
        "moved_card",
        "recording",
        "cut",
        "unsupported",
        "no_dispute",
        "short",
        "dead",
        "suppressed",
    ],
)
def test_false_matches_are_not_applied(case):
    inputs = scene(count=4 if case == "short" else 7)
    raw, base, src, im = inputs
    if case == "missing_name":
        im[556:584, 83:233] = 65
    if case == "wrong_hud":
        src["hud_card_profile"] = "name_over_hp"
    if case == "two_cards":
        im[[656, 745], 78:318] = [166, 214, 229]
    if case == "two_rings":
        cv2.circle(im, (280, 240), 8, (245, 245, 245), 2)
    if case == "wrong_roi":
        src["registration"]["rect"] = [0, 0, 300, 300]
    if case == "moved_card":
        src["name_templates"][0]["rect"][1] += 1
    if case == "recording":
        src["media_sha256"] = "other"
    if case == "unsupported":
        src.pop("name_templates")
    for tick, f in zip(raw["observations"], base["frames"], strict=True):
        d, q, _ = tick["detections"]
        if case == "overlap":
            q["center_px"] = [82, 80]
        if case == "stale_center":
            d["center_plot"] = [200, 50]
        if case == "weak_detection":
            d["detector_score"] = 0.3
        if case == "wrong_agent":
            d["visual_identity_scores"] = {"p1": 0.99}
        if case == "protected":
            d["named_pov_evidence"] = {"player_uid": "p5"}
        if case == "cut":
            tick["cut"] = True
        if case == "dead":
            f["players"][0]["life_state"] = "dead"
        if case == "suppressed":
            d["suppressed_uids"] = ["p0"]
        if case == "no_dispute":
            f["players"][5]["observation_ids"] = []
    before = deepcopy(raw)
    assert not play(inputs)["bindings"]
    assert before == raw


@pytest.mark.parametrize("vote", [0.97, 0.34, 0.01])
def test_cross_agent_directional_wedge_blocks_plain_ring(monkeypatch, vote):
    inputs = scene()
    for tick in inputs[0]["observations"]:
        tick["detections"][1]["visual_identity_scores"] = {"p1": vote}
    monkeypatch.setattr(
        focus, "_wedge_shape", lambda roi, pt, d: "single" if pt == [188, 100] else None
    )
    assert not play(inputs)["bindings"]


def test_duplicate_last_native_frame_invalidates_selection():
    inputs = scene()
    im = inputs[-1]
    stamps = [(i * 100, im) for i in range(7)] + [(600, np.zeros_like(im))]
    assert not play(inputs, frames=SimpleNamespace(items=lambda: stamps))["bindings"]


def test_cluster_of_weak_readings_reports_both_flanks(monkeypatch):
    inputs = scene(9, step=50)
    original = focus._read_tick

    def render(data, t, groups, im, card):
        row = original(data, t, groups, im, card)
        if row and t in (200, 250, 300):
            row["strong"] = False
        return row

    monkeypatch.setattr(focus, "_read_tick", render)
    rows = play(inputs)["bindings"]
    assert [sorted(r["supporting_times"]) for r in rows if not r["strong"]] == [
        [150, 350]
    ] * 3


def test_corrupt_or_unmatched_video_is_never_used():
    with pytest.raises(ValueError, match="pinned observer"):
        play(scene(), digest="different")
    inputs = scene()
    inputs[2].pop("name_templates")
    with patch.object(
        focus, "media_sha256", side_effect=AssertionError("unexpected video access")
    ):
        assert not focus.verify_focus(*inputs[:3])["bindings"]


def test_last_portrait_and_persistent_double_are_separate_review_causes():
    raw, base, source, _ = scene(17)
    for f, o in zip(base["frames"], raw["observations"], strict=True):
        f["players"][0].update(position=[10, 90], observation_ids=[])
        for d in o["detections"][:2]:
            d["visual_identity_scores"] = {"p9": 0.9}
    base["frames"][3]["players"][0]["observation_ids"] = ["last-portrait:p5:300"]
    windows = focus_windows(ObserverIndex(raw, base, source))
    assert {w["reason"] for w in windows} == {
        "crossed_last_portrait",
        "simultaneous_portraits",
    }


@pytest.mark.parametrize(
    "defect",
    [
        "raw_dead",
        "raw_missing",
        "raw_return",
        "raw_relocated",
        "no_life_segment",
        "no_votes",
        "rival_portrait",
        "shared",
        "other_name",
        "other_ring",
        "duplicate_time",
        "backwards_time",
        "negative_life",
    ],
)
def test_conflicts_with_a_different_player_or_raw_observation_are_atomic(defect):
    inputs = scene()
    raw, base, src, im = inputs
    frame = raw["frames"][3]
    tick = raw["observations"][3]
    frames = None
    if defect == "raw_dead":
        frame["players"][0]["life_state"] = "dead"
    if defect == "raw_missing":
        frame["players"].pop(0)
    if defect == "raw_return":
        frame["players"][0]["verified_life_return"] = True
    if defect == "raw_relocated":
        frame["players"][0]["verified_displacement"] = True
    if defect == "no_life_segment":
        base["frames"][3]["players"][0].pop("life_segment_id")
    if defect == "negative_life":
        frame["players"][0].update(life_state="unknown", conditional_alive=False)
    if defect == "no_votes":
        tick["detections"][1].pop("identity_scores")
    if defect == "rival_portrait":
        tick["detections"][2]["native_portrait_evidence"] = dict(
            player_uid="p0", similarity=0.98
        )
    if defect == "shared":
        tick["detections"][2]["shared_uids"] = ["p0", "p1"]
    if defect == "other_name":
        im[556:584, 83:233] = im[662:690, 83:233].copy()
    if defect == "other_ring":
        cv2.circle(im, (188, 100), 8, (245, 245, 245), 2)
    if defect in ("duplicate_time", "backwards_time"):
        stamps = [(o["video_ms"], im) for o in raw["observations"]]
        stamps.insert(4, (300 if defect == "duplicate_time" else 200, im))
        frames = SimpleNamespace(items=lambda: stamps)
    before = deepcopy(raw)
    assert not play(inputs, frames=frames)["bindings"]
    assert raw == before


def test_independent_review_windows_must_not_share_support():
    inputs = scene(62)
    raw, base, source, im = inputs
    for i, f in enumerate(base["frames"]):
        if i >= 59:
            f["players"][0].update(position=[20, 20], observation_ids=[f"{i * 100}/0"])
    dark = np.zeros_like(im)
    frames = {i * 100: im if i in (27, 28, 29, 32, 33) else dark for i in range(62)}
    result = play(inputs, frames=frames)
    assert len(result["windows"]) == 2
    assert result["readings"] == 5
    assert not result["bindings"]


def test_weak_outline_requires_confirmations_on_both_sides(monkeypatch):
    inputs = scene(9)
    original = focus._read_tick

    def render(data, t, groups, im, card):
        row = original(data, t, groups, im, card)
        if row and t in (0, 400, 800):
            row["strong"] = False
        return row

    monkeypatch.setattr(focus, "_read_tick", render)
    rows = play(inputs)["bindings"]
    assert [h["video_ms"] for h in rows] == list(range(100, 800, 100))
    assert sorted(rows[3]["supporting_times"]) == [300, 500]


def test_bright_background_with_no_portrait_votes_is_not_a_competing_player():
    inputs = scene()
    raw, _, _, im = inputs
    cv2.circle(im, (188, 100), 8, (255, 255, 255), 2)
    for tick in raw["observations"]:
        tick["detections"][1]["visual_identity_scores"] = {"p1": 0.002}
    assert len(play(inputs)["bindings"]) == 7


@pytest.mark.parametrize(
    "case",
    [
        "fleeting",
        "clean",
        "owned",
        "strong_detector",
        "portrait_vote",
        "identity_vote",
        "unknown_scores",
        "before",
        "after",
        "mirror",
        "weak_neighbor",
        "missing_frame",
    ],
)
def test_only_a_broken_ambiguous_and_isolated_flare_can_be_ignored(case, monkeypatch):
    inputs = scene()
    raw, base, _, _ = inputs
    obs = raw["observations"]
    det = dict(
        obs[3]["detections"][1],
        center_px=[340, 180],
        center_plot=[85, 45],
        detection_id="possible-flare",
        detector_score=0.42,
        identity_scores={"p1": 0.005},
        visual_identity_scores={"p1": 0.005},
    )
    obs[3]["detections"].append(det)
    if case == "owned":
        base["frames"][3]["players"][3]["observation_ids"] = [det["detection_id"]]
    if case == "strong_detector":
        det["detector_score"] = 0.6
    if case == "portrait_vote":
        det["visual_identity_scores"]["p1"] = 0.01
    if case == "identity_vote":
        det["identity_scores"]["p1"] = 0.01
    if case == "unknown_scores":
        det["identity_scores"] = {}
    if case in ("before", "after"):
        obs[2 if case == "before" else 4]["detections"].append(
            dict(det, detection_id="persists", center_px=[343, 183])
        )
    if case == "mirror":
        det["mirror_candidate"] = True
    if case == "weak_neighbor":
        obs[2]["detections"][0]["detector_score"] = 0.51
    if case == "missing_frame":
        obs[2]["cut"] = True

    def shape(roi, xy, diameter):
        if xy == [340, 180]:
            return "single" if case == "clean" else "multiple"
        return None

    monkeypatch.setattr(focus, "_wedge_shape", shape)
    hits = play(inputs)["bindings"]
    if case == "fleeting":
        assert len(hits) == 7
        assert hits[3]["background_wedges"] == ["possible-flare"]
    else:
        assert not hits
