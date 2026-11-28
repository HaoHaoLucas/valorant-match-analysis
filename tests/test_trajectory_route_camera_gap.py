import copy
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from src.vod_enrichment import trajectory_route_camera_gap as gap
from src.vod_enrichment.trajectory_route_export import measure, _viewer_frames


@pytest.mark.parametrize("kind", ["pause", "missing", "replay"])
def test_explicit_nonlive_samples_exclude_an_otherwise_fillable_camera_gap(kind):
    frames = [dict(video_ms=100*i, view_valid=i in (0, 20)) for i in range(21)]
    assert list(gap._gaps(frames)) == [(1, 20)]
    frames[10]["validity"] = dict(clock_span_kind=kind)
    assert list(gap._gaps(frames)) == []


def test_round_clock_must_advance_through_the_entire_gap():
    samples = [(i * 1000, 2, c) for i, c in enumerate((2, 1, 0, 99, 98, 97, 96))]
    assert gap._live_clock(samples, 0, 6000)
    assert not gap._live_clock(
        [(t, 3 if t < 3000 else r, c) for t, r, c in samples], 0, 6000
    )
    assert not gap._live_clock([(t, r, 80) for t, r, _ in samples], 0, 6000)
    assert not gap._live_clock(samples[:3] + samples[5:], 0, 6000)
    assert not gap._live_clock(samples, 0, 7000)
    assert not gap._live_clock([(0, 2, 32), (1000, 2, 31), (2000, 2, 98)], 0, 2000)


def test_estimation_uses_repeated_position_and_speed_support():
    a = gap._consistent_endpoint(
        [(100, [12, 2]), (400, [40, 40]), (700, [13, 2])], 800, True
    )
    b = dict(video_ms=3000, position=[30, 2])
    assert a["video_ms"] == 700 and a["supporting_ms"] == 100
    xy, radius = gap._estimate(1850, a, b, gap._curve(a, b, None))
    assert xy == [21.5, 2.0] and 0 < radius < 100
    assert gap._estimate(1850, None, b, None)[0] == b["position"]
    assert gap._estimate(1850, a, None, None)[0] == a["position"]
    distant = dict(video_ms=900, position=[90, 80])
    assert gap._estimate(800, a, distant, gap._curve(a, distant, None)) is None


def test_first_readable_live_clock_bounds_a_one_sided_suffix():
    readings = [(500, 1, 0), (3200, 2, 96), (4200, 2, 95), (5200, 2, 94), (6200, 2, 93)]
    assert gap._verified_window(readings, "map-r002", 5000) == readings[1:]
    assert not gap._verified_window(readings, "map-r001", 5000)


def test_endpoint_witness_must_be_on_same_side_of_known_displacement():
    frames = [
        dict(
            video_ms=t,
            round_uid="r",
            players=[
                dict(
                    player_uid="u", life_state="alive", verified_displacement=(t == 300)
                )
            ],
        )
        for t in range(0, 601, 100)
    ]
    votes = [(t, [3, 4]) for t in (190, 290, 300, 350, 510)]
    assert [t for t, _ in gap._clip_endpoint_votes(frames, 6, -1, "u", votes)] == [
        300,
        350,
        510,
    ]
    assert [t for t, _ in gap._clip_endpoint_votes(frames, 1, 1, "u", votes)] == [
        190,
        290,
    ]
    frames[3]["players"][0].update(verified_displacement=False, life_state="dead")
    assert [t for t, _ in gap._clip_endpoint_votes(frames, 6, -1, "u", votes)] == [510]
    assert [t for t, _ in gap._clip_endpoint_votes(frames, 1, 1, "u", votes)] == [190]


def run_gap(monkeypatch, dead=False, terminal=False, same_clock=True):
    # Roster order changes at recovery. A UID's evidence stays with its owner.
    people = ["measured", "held", "unresolved"]
    fs = []
    for i in range(24):
        t = 5000 + i * 200
        valid = i >= 15 and not terminal
        ps = []
        for j, u in enumerate(people):
            p = dict(
                player_uid=u,
                life_state="unknown",
                identity_status="unassigned",
                position=None,
                position_source=None,
                method="input_reconstruction",
                observation_ids=[],
            )
            if valid and u == "unresolved":
                p.update(
                    position=[30, 30],
                    position_source="prior_only",
                    method="inferred_prior_path",
                )
            elif valid:
                p.update(
                    position=[30 + j * 8, 15],
                    position_source="observed",
                    identity_status="assigned",
                    observation_ids=[u + str(t)],
                )
            if dead and u == "measured" and i == 8:
                p["life_state"] = "dead"
            ps.append(p)
        fs.append(
            dict(
                video_ms=t,
                round_uid="r2",
                view_valid=valid,
                players=ps if i < 15 else ps[::-1],
            )
        )
    doc = dict(frames=fs)
    monkeypatch.setattr(gap, "find_spec", lambda *_: True)
    monkeypatch.setattr(
        gap, "map_image", lambda *_: Path("/repo/web/public/minimaps/map.png")
    )
    monkeypatch.setitem(
        sys.modules,
        "rapidocr_onnxruntime",
        SimpleNamespace(RapidOCR=lambda **_: object()),
    )
    monkeypatch.setattr(gap.smoke_layout, "template", lambda *args, **kw: {})
    monkeypatch.setattr(
        gap.smoke_layout, "check", lambda *args: {"coordinate_transform_valid": True}
    )
    monkeypatch.setattr(gap.fragments, "_samples", lambda *args: ({}, {}))
    monkeypatch.setattr(
        gap.fragments, "_full_bank", lambda *args: ([1], [], None, None)
    )

    def images(path, start, stop, fps):
        for t in np.arange(start, stop, 250):
            yield t, np.full((1, 1, 3), t)

    monkeypatch.setattr(gap, "frames", images)
    monkeypatch.setattr(
        gap,
        "_header",
        lambda _, im: (
            2 if same_clock or im[0, 0, 0] < 6500 else 3,
            95 - int(im[0, 0, 0] // 1000),
        ),
    )
    monkeypatch.setattr(
        gap.visual,
        "match_frame",
        lambda im, *_: {
            "measured": dict(
                position=[20, 15],
                similarity=0.9,
                identity_margin=0.2,
                location_margin=0.3,
            )
        },
    )
    original = copy.deepcopy(doc)
    report = gap.apply(
        doc,
        original,
        dict(
            media_path="test",
            registration=dict(rect=[0, 0, 1, 1]),
            avatar_diameter_px=8,
        ),
        {},
        None,
    )
    return doc, original, report, people


def test_registered_positions_stay_separate_from_live_camera_estimates(monkeypatch):
    doc, original, report, roster = run_gap(monkeypatch)
    assert len(report) == 1 and report[0]["players"]["held"]["before"] is None
    ps = doc["frames"][3]["players"]
    assert [p["camera_gap_estimate"]["method"] for p in ps] == [
        "camera_gap_bridge",
        "camera_gap_backward_hold",
        "camera_gap_inherited_prior",
    ]
    assert all(
        p["position"] is None
        and p["identity_status"] == "unassigned"
        and p["camera_gap_estimate"]["conditional_alive"]
        for p in ps
    )
    assert ps[2]["camera_gap_estimate"]["radius_percent"] == 100
    measured = measure(doc)
    assert (
        measured["located"] == measure(original)["located"]
        and measured["camera_gap_estimated"] == 45
    )
    arr = _viewer_frames(doc, roster)
    assert arr[0][0][5] and not arr[1][0][5] and arr[15][0][5]
    assert arr[1][0][2:4] == ["prior_only", "ambiguous"]
    assert doc["frames"][15] == original["frames"][15]


def test_viewer_breaks_a_camera_estimate_at_a_verified_visual_switch(monkeypatch):
    doc, _, _, roster = run_gap(monkeypatch)
    point = doc["frames"][3]["players"][0]
    point["verified_displacement"] = {"kind": "visual_relocation", "evidence_id": "native:switch"}
    cells = _viewer_frames(doc, roster)
    assert not cells[2][0][5]
    assert cells[3][0][5]
    assert cells[3][0][9] == "visual_relocation"
    assert not cells[4][0][5]


@pytest.mark.parametrize("mode", ["death", "terminal", "other_round"])
def test_uncertain_round_or_death_blocks_camera_estimates(monkeypatch, mode):
    doc, _, report, _ = run_gap(
        monkeypatch,
        dead=mode == "death",
        terminal=mode == "terminal",
        same_clock=mode != "other_round",
    )
    if mode == "death":
        assert report and all(
            "camera_gap_estimate"
            not in next(p for p in f["players"] if p["player_uid"] == "measured")
            for f in doc["frames"]
        )
    else:
        assert not report
