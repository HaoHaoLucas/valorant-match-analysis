"""Portable synthetic checks. The scene uses no video assets, actual sample IDs or ratings."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from src.vod_enrichment.trajectory_branch_paths import _arbitrate
from src.vod_enrichment.trajectory_observer_index import ObserverIndex
from src.vod_enrichment import trajectory_carrier_anchor as a
from src.vod_enrichment import trajectory_carrier_pixels as pixels


def _pt(xy):
    return [v / 4 for v in xy]


def example():
    roster = [dict(player_uid=k, team_uid=t) for k, t in zip("hpr", "AAB")]
    src = dict(
        roster=roster,
        name_templates=[1] * 3,
        avatar_diameter_px=20,
        media_sha256="abc",
        map_id="m",
        registration=dict(
            rect=[0, 0, 400, 400], homography=[[0.25, 0, 0], [0, 0.25, 0], [0, 0, 1]]
        ),
    )
    interval = dict(
        round_uid="rnd",
        start_ms=0,
        end_ms=4800,
        status="resolved",
        mapping=dict(teal=dict(team_uid="A"), red=dict(team_uid="B")),
    )
    base = dict(
        map_uid="m", asset_id="asset", roster=roster, coordinate_space="plot_percent"
    )
    raw = dict(
        base,
        mode="video_only",
        avatar_diameter_px=20,
        observations=[],
        frames=[],
        spike_carrier_samples={},
        provenance=dict(media_sha256="abc", matched_replay_positions_used=False),
        hud_mapping=dict(round_uid="rnd", intervals=[interval]),
    )
    route = dict(base, frames=[], provenance=dict(upstream=dict(media_sha256="abc")))
    read = {}
    card = [0, 80, 33, 27]
    for t in range(0, 4801, 20):
        frame = dict(round_uid="rnd", video_ms=t, view_valid=True)
        raw["frames"].append(dict(frame))
        players = [
            dict(
                player_uid=u,
                life_state="alive",
                life_segment_id=0,
                position=None,
                observation_ids=[],
                break_before=t == 0,
                identity_status="ambiguous",
            )
            for u in "hpr"
        ]
        route["frames"].append(dict(frame, players=players))
        h, p, _ = players
        visible = t <= 3060
        tick = 60 <= t <= 3000 and t % 60 == 0
        ref = t >= 3300 and t % 120 == 0
        xy = [160 + t / 100, 160] if visible else [260, 210]
        item = [xy[0] - 8, xy[1] + 6]
        if visible:
            h.update(
                position=[5, 75],
                method="v2_bracket",
                position_source="interpolated",
                support_ids=["retired"],
            )
            p.update(
                position=[65, 52.5], method="v2_bracket", position_source="interpolated"
            )
            read[t] = dict(
                t=t,
                actual=t,
                name=["h", 0.9, card],
                item=dict(
                    pixel=item,
                    old=item,
                    legacy=None,
                    peak=0.81,
                    runner=0.31,
                    chroma=0.9,
                    yellow=55,
                ),
                features={},
            )
        if not tick and not ref:
            continue
        u = "h" if tick else "p"
        stamp = f"rnd:{t:.6f}"
        raw["spike_carrier_samples"][t] = dict(
            player_uid=u,
            video_ms=t,
            method="named_hud_and_minimap_spike",
            minimap_spike_crop_px=item,
            center=_pt(item),
            radius_percent=5,
            hud_badge_score=0.9,
            hud_badge_rect_px=card,
            evidence_ids=[f"{stamp}:hud-spike:{u}", f"{stamp}:minimap-spike"],
        )

        def box(name, center, score, v):
            return dict(
                detection_id=name,
                center_px=center,
                center_plot=_pt(center),
                detector_score=score,
                visual_team_uid="A",
                visual_identity_scores={v: 0.9},
            )

        peer = f"p{t}"
        boxes = [box(peer, [260, 210], 0.93, "p")]
        p.update(
            position=[65, 52.5],
            method="v2_track_assignment",
            position_source="observed",
            observation_ids=[peer],
        )
        if tick:
            name = f"free{t}"
            boxes.append(box(name, xy, 0.5 if 1200 < t < 1800 else 0.9, "h"))
            read[t]["features"][name] = [43, 5, 1, 0, 1, 33]
        if t == 600:
            boxes.append(box("retired", [20, 300], 0.35, "h"))
            read[t]["features"]["retired"] = [7, 2, 0, 0, 0, 15]
            h.update(
                method="v2_track_assignment",
                position_source="observed",
                observation_ids=["retired"],
            )
        raw["observations"].append(
            dict(frame, segment_id=1, roi_px=[0, 0, 400, 400], detections=boxes)
        )
    s = ObserverIndex(raw, route, src)
    surface = SimpleNamespace(distance_at=lambda xy: 3 if xy[0] < 10 else 0)
    return s, surface, read


def solution(s, f, rows):
    jobs = a.candidates(s, f)
    return a.proposal(s, f, jobs[0], rows) if jobs else (None, None)


def test_atomic_and_weak_boxes_never_fit():
    s, f, rows = example()
    base = deepcopy(s.frames)
    plan, proof = solution(s, f, rows)
    assert len(proof["direct"]) == 41 and len(proof["bridges"]) == 1
    weak = proof["bridges"][0]["weak_witnesses"]
    assert len(weak) == 9 and not set(weak).intersection(
        oid for _, _, refs in plan["points"] for oid in refs
    )
    assert plan["points"][0][1] == s.dets["free60"][1]["center_plot"]
    assert plan["points"][-1][1] == s.dets["free3000"][1]["center_plot"]
    for oid in weak:
        d = s.dets[oid][1]
        d["center_px"][1] += 1
        d["center_plot"] = _pt(d["center_px"])
    assert solution(s, f, rows)[0] == plan
    assert (
        _arbitrate(s, [plan, plan], surface=f)["applied_cells"] == 0
        and s.frames == base
    )
    assert _arbitrate(s, [plan], surface=f)["applied_cells"] == 154
    for before, after in zip(base, s.frames):
        assert before["players"][1:] == after["players"][1:]
        if after["video_ms"] > 3060:
            assert before == after
            continue
        old = before["players"][0]
        new = after["players"][0]
        assert not new["observation_ids"] and "retired" not in new["support_ids"]
        assert all(
            old.get(k) == new.get(k)
            for k in ("break_before", "life_segment_id", "life_state")
        )


@pytest.mark.parametrize(
    "kind",
    [
        "cut",
        "raw_cut",
        "outage",
        "death",
        "break",
        "life_segment",
        "manual",
        "barrier",
        "old_appears_real",
        "stale_pts",
        "missing_frame",
        "lost_name",
        "name_switch",
        "card_switch",
        "item_shift",
        "item_rival",
        "bad_chroma",
        "weak_removed",
        "weak_rival",
        "weak_other_team",
        "weak_arc",
        "weak_identity_suppressed",
        "peer_on_box",
        "owner",
        "identity_support",
        "retired_shared",
        "wrong_mapping",
        "missed_start",
        "missed_end",
        "other_strong_vote",
        "second_residual",
        "misregistered",
        "not_video_only",
        "no_calibration",
        "segment_switch",
        "old_confident",
        "old_moved",
        "old_gap",
        "raw_spike_bad",
        "contradictory_source",
        "calibration_leak",
        "late_weak",
        "early_weak",
        "raw_replay",
        "nonstandard",
        "invalid_surface",
        "wrong_asset",
        "unknown_life",
    ],
)
def test_whole_proposal_is_rejected(kind):
    s, f, rows = example()
    (job,) = a.candidates(s, f)
    t = 1500
    row = rows[t]
    d = s.dets["free1500"][1]
    holder = s.player(t, "h")
    peer = s.player(t, "p")
    if kind == "cut":
        s.tm[t]["cut"] = True
    elif kind == "raw_cut":
        s.raw["frames"][s.index[t]]["cut"] = True
    elif kind == "outage":
        s.tm[t]["view_valid"] = False
    elif kind == "death":
        holder["life_state"] = "dead"
    elif kind == "break":
        holder["break_before"] = True
    elif kind == "life_segment":
        holder["life_segment_id"] = 1
    elif kind == "manual":
        holder["provenance"] = {"human_confirmed": True}
    elif kind == "barrier":
        s.barriers.add(("h", t))
    elif kind == "old_appears_real":
        rows[600]["features"]["retired"] = [42, 5, 0, 0, 1, 31]
    elif kind == "stale_pts":
        rows[1520]["actual"] = 1540
    elif kind == "missing_frame":
        del rows[1520]
    elif kind == "lost_name":
        rows[1520]["name"] = None
    elif kind == "name_switch":
        row["name"][0] = "p"
    elif kind == "card_switch":
        rows[1520]["name"][2] = [0, 100, 33, 27]
    elif kind == "item_shift":
        rows[1540]["item"]["pixel"] = [44, 60]
    elif kind == "item_rival":
        row["item"]["runner"] = 0.72
    elif kind == "bad_chroma":
        row["item"]["chroma"] = 0.7
    elif kind == "weak_removed":
        s.obs[t]["detections"].remove(d)
    elif kind == "weak_rival":
        d["visual_identity_scores"]["p"] = 0.75
    elif kind == "weak_other_team":
        d["visual_team_uid"] = "B"
    elif kind == "weak_arc":
        row["features"]["free1500"] = [14, 1, 0, 0, 0, 24]
    elif kind == "weak_identity_suppressed":
        d["suppressed_uids"] = ["h"]
    elif kind == "peer_on_box":
        peer["position"] = d["center_plot"]
    elif kind == "owner":
        peer["observation_ids"] = ["free1500"]
    elif kind == "identity_support":
        peer["identity_support_ids"] = ["free1500"]
    elif kind == "retired_shared":
        peer["native_neighbor_ids"] = ["retired"]
    elif kind == "wrong_mapping":
        s.raw["hud_mapping"]["intervals"][0]["status"] = "unknown"
    elif kind == "missed_start":
        rows[0]["name"] = None
    elif kind == "missed_end":
        rows[3060]["item"] = None
    elif kind == "other_strong_vote":
        s.dets["p1500"][1]["visual_identity_scores"]["h"] = 0.85
    elif kind == "second_residual":
        other = deepcopy(d)
        other["detection_id"] = "extra"
        other["center_px"][0] += 10
        other["center_plot"] = _pt(other["center_px"])
        s.dets["extra"] = t, other
        s.obs[t]["detections"].append(other)
    elif kind == "misregistered":
        d["center_plot"] = [10, 10]
    elif kind == "not_video_only":
        s.raw["provenance"]["matched_replay_positions_used"] = True
    elif kind == "no_calibration":
        for a0, q in s.spk.items():
            if a0 > 3060:
                q["player_uid"] = "h"
    elif kind == "segment_switch":
        s.obs[t]["segment_id"] = 2
    elif kind == "old_confident":
        s.dets["retired"][1]["detector_score"] = 0.8
    elif kind == "old_moved":
        holder["position"] = [5, 50]
    elif kind == "old_gap":
        holder["position"] = None
    elif kind == "raw_spike_bad":
        s.spk[t]["evidence_ids"] = []
    elif kind == "contradictory_source":
        s.spk[t]["player_uid"] = "p"
    elif kind == "calibration_leak":
        job["profile"]["calibration"][0]["t"] = t
    elif kind == "late_weak":
        s.dets["free3000"][1]["detector_score"] = 0.65
    elif kind == "early_weak":
        s.dets["free60"][1]["detector_score"] = 0.65
    elif kind == "raw_replay":
        s.raw["frames"][s.index[t]]["validity"] = {"broadcast_replay": True}
    elif kind == "nonstandard":
        s.src["hud_card_profile"] = "name_over_hp"
    elif kind == "invalid_surface":
        f.distance_at = lambda xy: 3
    elif kind == "wrong_asset":
        s.src["media_sha256"] = "bad"
    elif kind == "unknown_life":
        holder["life_state"] = "unknown"
    else:
        raise AssertionError(kind)
    before = deepcopy(s.frames)
    with pytest.raises(a.Rejected):
        a.proposal(s, f, job, rows)
    assert before == s.frames


def _detached(s, rows, t, old):
    rows[t]["item"].update(old=old, legacy=[0.17, 0.4])
    if t in s.spk:
        s.spk[t].update(minimap_spike_crop_px=old, center=_pt(old))


def test_detached_old_blob_requires_separate_pixel_counterproof():
    s, f, rows = example()
    _detached(s, rows, 1500, [20, 50])
    plan, e = solution(s, f, rows)
    assert plan and len(e["discarded_markers"]) == 1
    for disputed in (None, [0.4, 0.5], [0.2, 0.7]):
        rows[1500]["item"]["legacy"] = disputed
        with pytest.raises(a.Rejected):
            solution(s, f, rows)
    _detached(s, rows, 1500, [20, 50])
    _detached(s, rows, 1520, [21, 51])
    with pytest.raises(a.Rejected, match="coherent_detached_run"):
        solution(s, f, rows)
    _detached(s, rows, 1560, [20, 260])
    with pytest.raises(a.Rejected, match="repeated_detached_source"):
        solution(s, f, rows)


def test_yellow_shape_finds_both_peaks_and_does_not_chase_a_leaf():
    chip = np.zeros((19, 19, 3), np.uint8)
    chip[4:14, 4:14] = [0, 210, 235]
    chip[6:10, 5:11] = 0
    atlas = pixels.mask(chip) * 255, pixels.chroma(chip)
    roi = np.zeros((100, 100, 3), np.uint8)
    roi[12:31, 12:31] = chip
    roi[72:76, 10:37] = [0, 210, 235]
    one = pixels.locate(roi, atlas, [25, 74])
    assert (
        one["peak"] > 0.99
        and one["chroma"] > 0.99
        and one["peak"] - one["runner"] > 0.15
    )
    roi[50:69, 60:79] = chip
    two = pixels.locate(roi, atlas, [25, 74])
    assert two["peak"] - two["runner"] < 0.15


@pytest.mark.parametrize(
    "pts", [[0, 40], [0, 20, 20, 40], [0, 10, 20, 40], [0, 21.1, 40], [0, 20, 40, 40]]
)
def test_unmatched_decoded_pts(monkeypatch, pts):
    monkeypatch.setattr(pixels, "frames", lambda *a, **k: ((t, None) for t in pts))
    with pytest.raises(a.Rejected):
        list(pixels.exact_images({"media_path": "x"}, [0, 20, 40], dense=True))


@pytest.mark.parametrize(
    "matrix", [None, [[1, 0, 0]], np.eye(3).tolist(), np.zeros((3, 3)).tolist()]
)
def test_unregistered_pixel_grid_does_not_decode(matrix):
    s, f, _ = example()
    s.src["registration"]["homography"] = matrix
    assert not a.candidates(s, f)


def test_missing_media_and_modified_video(tmp_path):
    s, f, _ = example()
    path = tmp_path / "source.mp4"
    s.src["media_path"] = str(path)
    plans, reports = a.repairs(s, f)
    assert not plans and reports[0]["reason"] == "missing_media"
    path.write_bytes(b"different")
    with pytest.raises(ValueError, match="archived detector input"):
        a.repairs(s, f)


def test_fractional_frame_mismatch_is_not_an_exact_decode(monkeypatch):
    monkeypatch.setattr(
        pixels, "frames", lambda *a, **k: ((t, None) for t in (0, 20.1, 40))
    )
    with pytest.raises(a.Rejected, match="decoder_mismatch"):
        list(pixels.exact_images({"media_path": "x"}, [0, 20, 40], dense=True))


def test_receipt_distinguishes_holder_from_occluded_teammate(monkeypatch):
    s, f, rows = example()
    monkeypatch.setattr(a, "capture", lambda *args: rows)
    plans, reports = a.repairs(s, f, decoder=lambda *args: None)
    assert reports[0]["status"] == "proposed"
    plan = plans[0]
    assert plan["kind"] == "verified_carrier_bracket"
    assert plan["carrier_uid"] == plan["uid"]
    assert len(set(plan["calibration_ids"])) >= 8
    proof = _arbitrate(s, plans, surface=f)
    assert proof["windows"][0]["status"] == "accepted"
    assert s.frames[0]["players"][0]["position_source"] == "extrapolated"
    assert s.frames[4]["players"][0]["position_source"] == "interpolated"
