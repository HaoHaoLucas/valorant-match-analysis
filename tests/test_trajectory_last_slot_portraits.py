"""The last open slot on a roster is weak evidence for a stationary mark."""

from copy import deepcopy

import numpy as np
import pytest

from src.vod_enrichment.trajectory_decisions import Decisions
from src.vod_enrichment.trajectory_last_slot_portraits import (
    ORIGIN,
    propose_last_slot_paths,
)


class Floor:
    def distance_at(self, xy):
        return 0


def _scene():
    teammates = ("p", "a", "b", "c", "d")
    roster = [dict(player_uid=u, team_uid="one", agent=u) for u in teammates] + [
        dict(player_uid="mirror", team_uid="two", agent="p")
    ]
    reg = dict(
        rect=[0, 0, 320, 320], homography=[[0.3125, 0, 0], [0, 0.3125, 0], [0, 0, 1]]
    )
    source = dict(avatar_diameter_px=18, registration=reg, media_sha256="a" * 64)
    provenance = dict(media_sha256=source["media_sha256"])
    route = dict(frames=[], roster=roster, provenance=dict(upstream=provenance))
    raw = dict(
        observations=[],
        roster=roster,
        avatar_diameter_px=18,
        provenance=provenance,
        coordinate_space="plot_percent",
    )
    isolated = dict(p=(40, 50), a=(80, 50), b=(120, 50), c=(200, 50), d=(245, 50))
    peers = dict(isolated, p=(100, 116), a=(90, 110), b=(110, 110))
    for i in range(32):
        t = 10000 + i * 100
        states, detections = [], []
        for u in (*teammates, "mirror"):
            old = dict(
                player_uid=u,
                life_state="alive",
                life_segment_id=1,
                position_source="observed",
                identity_status="assigned",
                observation_ids=[f"{u}-{i}"],
                method="v2_track_assignment",
                break_before=False,
            )
            states.append(old)
            if u == "mirror":
                old["position"] = [80, 80]
                continue
            xy = (isolated if i >= 25 else peers)[u]
            if u == "p" and i < 25:
                if not 10 <= i <= 15:
                    old.update(
                        position=None,
                        position_source=None,
                        method="unsupported_identity_prior",
                        break_before=True,
                        identity_status="unassigned",
                        observation_ids=[],
                    )
                    continue
                xy = (230, 220)
                old.update(
                    method="v2_last_team_slot",
                    identity_status="ambiguous",
                    position_source="tracked",
                    break_before=(i == 10),
                )
            px = [v + 0.5 for v in xy]
            old["position"] = [v / 3.2 for v in px]
            detections.append(
                dict(
                    center_plot=old["position"],
                    center_px=px,
                    detection_id=f"{u}-{i}",
                    detector_score=0.92,
                    visual_team_uid="one",
                    visual_identity_scores={
                        u: 0.06 if old["identity_status"] == "ambiguous" else 0.99
                    },
                )
            )
        frame = dict(round_uid="r", video_ms=t, view_valid=True, players=states)
        route["frames"].append(frame)
        raw["observations"].append(
            dict(
                round_uid="r",
                video_ms=t,
                view_valid=True,
                detections=detections,
                roi_px=reg["rect"],
            )
        )
    raw["frames"] = deepcopy(route["frames"])
    return raw, route, source


def _reader(mode="normal"):
    rng = np.random.default_rng(42)
    dy, dx = np.mgrid[-10:11, -10:11]
    r2 = dx**2 + dy**2
    patches = {u: rng.integers(0, 220, (21, 21, 3), np.uint8) for u in "pabcd"}
    for crop in patches.values():
        crop[r2 > 7**2] = [195, 240, 10]

    def draw(positions):
        img = np.full((320, 320, 3), 105, np.uint8)
        for u, x, y in positions:
            crop = img[y - 10 : y + 11, x - 10 : x + 11]
            crop[r2 <= 9**2] = patches[u][r2 <= 9**2]
        return img

    others = [("c", 200, 50), ("d", 245, 50)]
    buy = draw([("p", 100, 110), ("a", 81, 110), ("b", 119, 110), *others])
    direct = draw([("p", 40, 50), ("a", 80, 50), ("b", 120, 50), *others])
    pair = [("a", 90, 110), ("b", 110, 110), *others]
    overlap = draw(([("p", 100, 116)] if mode != "peers_only" else []) + pair)
    if mode == "real_ring":
        overlap[210:231, 220:241] = patches["p"]

    def read(media, stamps, rect, scale):
        assert rect == [0, 0, 320, 320] and scale == 1
        return {
            t: (
                t + (2 if mode == "wrong_pts" else 0),
                buy if t < 10000 else direct if t >= 12500 else overlap,
            )
            for t in stamps
            if mode != "missing_buy" or t >= 10000
        }

    return read


def _run(raw, route, source, mode="normal"):
    return propose_last_slot_paths(
        raw, route, surface=Floor(), source=source, read=_reader(mode)
    )


def test_only_occluded_portrait_replaces_the_static_guess():
    raw, route, source = _scene()
    original = deepcopy(route)
    report = _run(raw, route, source)
    assert report["proposed"] == 1, report["windows"]
    assert route == original
    assert report["windows"][0]["selected_peers"] == ["a", "b"]
    result = Decisions(route, None).alternatives({ORIGIN: report})
    assert (
        result["applied_cells"]
        == result["providers"][ORIGIN]["retired_observations"]
        == 6
    )
    for i, (a, b) in enumerate(zip(original["frames"], route["frames"])):
        if not 10 <= i <= 15:
            assert a == b
            continue
        assert a["players"][1:] == b["players"][1:]
        new = b["players"][0]
        assert new["identity_status"] == "ambiguous"
        assert new["position_source"] == "interpolated"
        assert new["position"] == pytest.approx([100.5 / 3.2, 116.5 / 3.2])
        assert new["break_before"] == (i == 10)
        assert not new["observation_ids"]
        assert new["rejected_observation_ids"] == [f"p-{i}"]
        assert set(new["support_ids"]).isdisjoint(new["rejected_observation_ids"])
        left, right = new["partial_portrait_pts"]
        assert left < b["video_ms"] < right


@pytest.mark.parametrize(
    "mode", ["peers_only", "real_ring", "wrong_pts", "missing_buy"]
)
def test_partial_pixels_must_add_independent_evidence(mode):
    assert not _run(*_scene(), mode=mode)["proposals"]


@pytest.mark.parametrize(
    "case",
    [
        "no_binding",
        "hash",
        "early_clip",
        "replay",
        "scoped",
        "decoy",
        "strong",
        "suppressed",
        "cut",
        "moving",
        "boundary",
        "other_anchor",
        "mirror_missing",
        "mirror_near",
    ],
)
def test_other_evidence_and_boundaries_are_protected(case):
    raw, route, source = _scene()
    f = route["frames"][12]
    if case == "no_binding":
        source.pop("media_sha256")
        raw["provenance"].pop("media_sha256")
    if case == "hash":
        source["media_sha256"] = "b" * 64
    if case == "early_clip":
        source["intervals"] = {"1": [2000, 4900]}
    if case == "replay":
        raw["broadcast_replay_intervals_ms"] = [[4200, 6000]]
    if case == "scoped":
        raw["minimap_team_uid"] = "one"
    if case == "decoy":
        raw["roster"][1]["agent"] = "Yoru"
    if case == "strong":
        raw["observations"][12]["detections"][0]["visual_identity_scores"] = {"a": 0.9}
    if case == "suppressed":
        raw["observations"][12]["detections"][0]["suppressed_uids"] = ["p"]
    if case == "cut":
        raw["observations"][9]["cut"] = True
    if case == "moving":
        raw["observations"][16]["roi_px"] = [3, 0, 320, 320]
    if case == "boundary":
        f["players"][0]["verified_displacement"] = True
    if case == "other_anchor":
        route["frames"][9]["players"][0]["position"] = [35, 42]
    if case.startswith("mirror"):
        for row in route["frames"]:
            row["players"][-1]["position"] = (
                None if case == "mirror_missing" else [31, 36]
            )
    assert not _run(raw, route, source)["proposals"]


@pytest.mark.parametrize(
    "case",
    ["unbracketed", "bad_id", "gap", "external_support", "other_method", "swapped"],
)
def test_partial_window_cannot_retire_only_some_evidence(case):
    raw, route, source = _scene()
    report = _run(raw, route, source)
    updates = report["proposals"]
    new = updates[2]["replacement"]
    if case == "unbracketed":
        new["partial_portrait_pts"] = [11100, 11200]
    if case == "bad_id":
        new["rejected_observation_ids"] = ["unrelated"]
    if case == "gap":
        del updates[2]
    if case == "external_support":
        route["frames"][18]["players"][0]["support_ids"] = ["p-13"]
    if case == "other_method":
        route["frames"][12]["players"][0]["method"] = "v2_track_assignment"
    if case == "swapped":
        updates[2], updates[3] = updates[3], updates[2]
    original = deepcopy(route)
    assert Decisions(route, None).alternatives({ORIGIN: report})["applied_cells"] == 0
    assert route == original


@pytest.mark.parametrize(
    "case", ["mirror", "hidden", "dead_peer", "segment", "peer_cut", "peer_absent"]
)
def test_a_single_conflicting_tick_blocks_the_whole_path(case):
    raw, route, source = _scene()
    for data in (raw, route):
        frame = data["frames"][12]
        peer, mirror = frame["players"][1], frame["players"][-1]
        if case == "mirror":
            mirror["position"] = [100.5 / 3.2, 116.5 / 3.2]
        if case == "hidden":
            mirror["position"] = None
        if case == "dead_peer":
            peer["life_state"] = "dead"
        if case == "segment":
            peer["life_segment_id"] = 2
        if case == "peer_cut":
            peer["break_before"] = True
        if case == "peer_absent":
            peer["position"] = None
    assert not _run(raw, route, source)["proposals"]


@pytest.mark.parametrize("section", [slice(1, None), slice(None, -1), slice(1, -1)])
def test_truncated_claim_cannot_teleport_back_to_either_end_of_the_mark(section):
    raw, route, source = _scene()
    report = _run(raw, route, source)
    assert report["proposed"] == 1
    report["proposals"] = report["proposals"][section]
    original = deepcopy(route)
    result = Decisions(route, None).alternatives({ORIGIN: report})
    assert not result["applied_cells"]
    assert route == original


@pytest.mark.parametrize("fps", [30, 60, 120, 144])
def test_crop_reader_chooses_nearest_presentation_time(monkeypatch, tmp_path, fps):
    import sys
    from fractions import Fraction
    from types import SimpleNamespace
    from src.vod_enrichment.trajectory_slot_visual import crop_reader

    class Video:
        streams = SimpleNamespace(video=[SimpleNamespace(time_base=Fraction(1, fps))])

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def seek(self, *args, **kwargs):
            pass

        def decode(self, stream):
            for stamp in range(fps - 2, fps + 3):
                yield SimpleNamespace(
                    pts=stamp,
                    time_base=stream.time_base,
                    width=60,
                    height=60,
                    to_ndarray=lambda format: np.zeros((60, 60, 3), np.uint8),
                )

    video = tmp_path / "simulated"
    video.touch()
    monkeypatch.setitem(sys.modules, "av", SimpleNamespace(open=lambda path: Video()))
    readings = crop_reader(
        video, [999.9, 1000, 1000 + 1000 / fps, 5000], [0, 0, 32, 32], 1
    )
    assert readings[999.9][0] == readings[1000][0] == 1000
    assert readings[1000 + 1000 / fps][0] == pytest.approx(1000 + 1000 / fps)
    assert 5000 not in readings


@pytest.mark.parametrize(
    "overlap", ["other_round", "other_replay", "raw_replay", "clear"]
)
def test_previous_broadcast_intervals_never_supply_buy_phase_templates(overlap):
    raw, route, source = _scene()
    for frame in raw["frames"] + raw["observations"] + route["frames"]:
        frame["round_uid"] = "10-m1-r002"
    source["intervals"] = {"2": [10000, 13100], "1": [0, 3000]}
    if overlap == "other_round":
        source["intervals"]["1"] = [0, 10000]
    if overlap == "other_replay":
        source["broadcast_replay_intervals_ms"] = {"1": [[3700, 9800]], "2": []}
    if overlap == "raw_replay":
        raw["broadcast_replay_intervals_ms"] = [[2500, 3800]]
    assert bool(_run(raw, route, source)["proposals"]) == (overlap == "clear")


@pytest.mark.parametrize("case", ["weak_mirror", "far_peers"])
def test_another_unverified_slot_or_a_far_pair_cannot_anchor_the_estimate(case):
    raw, route, source = _scene()
    for data in (raw, route):
        p = data["frames"][12]["players"]
        if case == "weak_mirror":
            p[-1].update(
                method="v2_last_team_slot",
                position_source="tracked",
                identity_status="ambiguous",
            )
        else:
            p[1]["position"] = [90.5 / 3.2, 70.5 / 3.2]
            p[2]["position"] = [110.5 / 3.2, 70.5 / 3.2]
    assert not _run(raw, route, source)["proposals"]
