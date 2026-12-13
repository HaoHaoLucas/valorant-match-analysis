"""Exercise visual proposals through the same transaction used by the tracker."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
from src.vod_enrichment.trajectory_partial_opening import propose_partial_opening

import pytest

from src.vod_enrichment.trajectory_decisions import Decisions
from src.vod_enrichment.trajectory_occlusion_review import PARTIAL, COVERED, BACKGROUND
from src.vod_enrichment.trajectory_covered_visual import registered_crops


def _window():
    roster = [dict(player_uid=u, team_uid="red") for u in "abcde"]
    data = dict(roster=roster, frames=[])
    native = dict(observations=[], frames=[], roster=roster, avatar_diameter_px=16)
    templates = {u: [] for u in "abcde"}
    samples = []
    proposals = []
    for i in range(11):
        t = i * 100
        f = dict(video_ms=t, view_valid=True, round_uid="r")
        tick = dict(f, segment_id=1, detections=[], roi_px=[0, 0, 200, 200])
        states = []
        for m in roster:
            u = m["player_uid"]
            oid = f"{u}{i}"
            xy = [10 + min(i, 5), 15]
            p = dict(
                player_uid=u,
                life_state="alive",
                life_segment_id=0,
                position=xy,
                identity_status="assigned",
                position_source="observed",
                method="v2_track_assignment",
                observation_ids=[oid],
                break_before=False,
            )
            states.append(p)
            tick["detections"].append(
                dict(
                    detection_id=oid,
                    visual_team_uid="red",
                    detector_score=0.93,
                    visual_identity_scores={u: 0.98},
                    center_plot=xy,
                    center_px=[2 * n for n in xy],
                )
            )
            if i > 5:
                templates[u].append(oid)
            if i < 5 and u == "a":
                samples.append(
                    dict(
                        video_ms=t, detection_id=oid, error=12, margin=20, visible_px=98
                    )
                )
                p.update(
                    position=[15, 15],
                    position_source="prior_only",
                    method="v2_last_or_next_location",
                    identity_status="ambiguous",
                    observation_ids=[],
                    support_ids=["a5"],
                )
                new = dict(
                    p,
                    position=xy,
                    position_source="extrapolated",
                    method="opening_crowd_estimate",
                    identity_candidates=[u],
                    support_ids=[oid, f"a{i + 1}"],
                    break_before=(i == 0),
                    uncertainty=dict(radius_percent=6.0),
                )
                proposals.append(
                    dict(video_ms=t, player_uid=u, window_id=0, replacement=new)
                )
        data["frames"].append(dict(f, players=states))
        native["frames"].append(dict(f, players=deepcopy(states)))
        native["observations"].append(tick)
    report = dict(
        start_ms=0,
        ticks=5,
        nearby_ticks=5,
        end_ms=400,
        anchor_ms=500,
        anchor_id="a5",
        status="proposed",
        player_uid="a",
        templates=templates,
        samples=samples,
        evidence="unclaimed_partial_portraits",
    )
    return data, native, {PARTIAL: dict(windows=[report], proposals=proposals)}


def test_partial_track_keeps_coverage_life_and_measurement_ownership():
    routes, raw, providers = _window()
    old = deepcopy(routes)
    assert (
        Decisions(routes, None).alternatives(providers, native=raw)["applied_cells"]
        == 5
    )
    for i, (f, before) in enumerate(zip(routes["frames"], old["frames"])):
        if i >= 5:
            assert f == before
            continue
        p = f["players"][0]
        assert p["position"] == [10 + i, 15]
        assert p["identity_status"] == "ambiguous"
        assert not p["observation_ids"]
        assert f["players"][1:] == before["players"][1:]


@pytest.mark.parametrize(
    "case",
    [
        "duplicate",
        "missing",
        "owner",
        "foreign",
        "wrong_time",
        "cut",
        "replay",
        "lost_life",
        "different_life",
        "life_source",
        "suppressed",
        "prior_removed",
        "hole",
        "suffix",
        "old_break",
        "new_break",
        "jump",
        "protected",
        "bad_pair",
        "missing_template",
        "wrong_template",
        "human",
        "no_anchor",
        "radius",
        "uncertain",
        "other_round",
        "invalid_roi",
        "mislabelled",
        "stale_center",
        "injected_measurement",
    ],
)
def test_one_bad_reference_vetoes_the_whole_window(case):
    routes, raw, providers = _window()
    provider = providers[PARTIAL]
    report = provider["windows"][0]
    new = provider["proposals"][2]["replacement"]
    f = routes["frames"][2]
    old = f["players"][0]
    tick = raw["observations"][2]
    q = tick["detections"][0]
    if case == "duplicate":
        tick["detections"].append(deepcopy(q))
    if case == "missing":
        tick["detections"].pop(0)
    if case == "owner":
        f["players"][1]["observation_ids"] = ["a2"]
    if case == "foreign":
        q["visual_team_uid"] = "other"
    if case == "wrong_time":
        tick["video_ms"] += 1
    if case == "cut":
        raw["frames"][2]["validity"] = dict(cut=True)
    if case == "replay":
        tick["validity"] = dict(broadcast_replay=True)
    if case == "lost_life":
        raw["frames"][2]["players"][0]["life_state"] = "unknown"
    if case == "different_life":
        raw["frames"][2]["players"][0]["life_segment_id"] = 1
    if case == "life_source":
        new["life_source"] = "manual"
    if case == "suppressed":
        q["suppressed_uids"] = ["a"]
    if case == "prior_removed":
        old["position"] = None
    if case == "hole":
        provider["proposals"].pop(2)
    if case == "suffix":
        provider["proposals"].pop()
    if case == "old_break":
        old["break_before"] = True
    if case == "new_break":
        new["break_before"] = True
    if case == "jump":
        new["position"] = [90, 10]
    if case == "protected":
        old["identity_status"] = "assigned"
    if case == "bad_pair":
        new["support_ids"] = ["a1", "a4"]
    if case == "missing_template":
        report["templates"]["b"][0] = "b-not-real"
    if case == "wrong_template":
        report["templates"]["b"][0] = "c6"
    if case == "human":
        old["provenance"] = dict(human_confirmed=True)
    if case == "no_anchor":
        report["anchor_id"] = "a6"
    if case == "radius":
        new["uncertainty"]["radius_percent"] = 1
    if case == "uncertain":
        old["uncertainty"] = dict(radius_percent=12)
    if case == "other_round":
        tick["round_uid"] = "next"
    if case == "invalid_roi":
        raw["frames"][2]["validity"] = dict(registration_valid=False)
    if case == "mislabelled":
        new["method"] = "v2_track_assignment"
    if case == "stale_center":
        q["center_plot"] = [12, 15.5]
    if case == "injected_measurement":
        new["observation_ids"] = ["a2"]
    before = deepcopy(routes)
    result = Decisions(routes, None).alternatives(providers, native=raw)
    assert result["applied_cells"] == 0
    assert routes == before


@pytest.mark.parametrize("origin", [COVERED, BACKGROUND])
def test_providers_cannot_borrow_another_providers_window(origin):
    routes, raw, providers = _window()
    assert not Decisions(routes, None).alternatives(
        {origin: providers[PARTIAL]}, native=raw
    )["applied_cells"]


def test_sparse_decoding_checks_native_pts_for_every_frame():
    src = dict(registration=dict(rect=[0, 0, 200, 200]))
    calls = []

    def read(media, stamps, rect, scale):
        calls.append(stamps)
        return {t: (t + 0.005 if t == 8000 else t, object()) for t in stamps}

    assert not registered_crops(src, None, [100, 200, 8000], 1, read)
    assert calls == [[100, 200], [8000]]


def test_media_mismatch_is_fatal_before_decoding(tmp_path):
    media = tmp_path / "source.mp4"
    media.write_bytes(b"changed")
    with pytest.raises(ValueError, match="archived detector"):
        registered_crops(dict(media_sha256="old"), media, [100], 1)


def _crowded_opening():
    """Synthetic native images with five teammates and a masked first portrait."""
    rng = np.random.default_rng(9)
    roster = [dict(player_uid=u, team_uid="T", agent=f"hero-{u}") for u in "abcde"]
    portraits = {u: rng.integers(15, 240, (17, 17, 3), dtype=np.uint8) for u in "abcde"}
    routes = dict(roster=roster, frames=[], coordinate_space="plot_percent")
    raw = dict(
        roster=roster,
        frames=[],
        coordinate_space="plot_percent",
        observations=[],
        avatar_diameter_px=16,
    )
    images = {}
    for i in range(41):
        t = i * 100
        f = dict(video_ms=t, round_uid="r", view_valid=True, players=[])
        obs = dict(
            video_ms=t,
            round_uid="r",
            view_valid=True,
            roi_px=[0, 0, 200, 200],
            segment_id=1,
            detections=[],
        )
        im = np.zeros((200, 200, 3), np.uint8)
        for j, u in enumerate("abcde"):
            cx = 40 + min(i, 30)
            x, y = (
                (cx, 60)
                if u == "a"
                else ((cx + 7, 60) if u == "b" and i < 30 else (10 + 35 * j, 130))
            )
            oid = f"{u}{i}"
            p = dict(
                player_uid=u,
                life_state="alive",
                life_segment_id=0,
                position=[x / 2, y / 2],
                method="v2_track_assignment",
                identity_status="assigned",
                position_source="observed",
                observation_ids=[oid],
                break_before=False,
            )
            d = dict(
                detection_id=oid,
                center_plot=[x / 2, y / 2],
                center_px=[x, y],
                detector_score=0.91,
                visual_team_uid="T",
                visual_identity_scores={u: 0.96},
                identity_scores={u: 0.96},
            )
            if u == "a" and i < 30:
                p.update(
                    method="v2_last_or_next_location",
                    position_source="prior_only",
                    position=[35, 30],
                    observation_ids=[],
                    support_ids=["a30"],
                    identity_status="ambiguous",
                )
                d.update(visual_identity_scores={u: 0.15}, identity_scores={u: 0.15})
            f["players"].append(p)
            if u == "a" and 5 < i < 30:
                continue
            obs["detections"].append(d)
            im[y - 8 : y + 9, x - 8 : x + 9] = portraits[u]
        routes["frames"].append(f)
        raw["frames"].append(deepcopy(f))
        raw["observations"].append(obs)
        images[t] = im
    return routes, raw, images


@pytest.mark.parametrize(
    "case",
    [
        "ok",
        "unexplained_segment",
        "late_unexplained_segment",
        "broken_anchor",
        "dead_seed",
        "cut_seed",
        "shared_center",
        "native_owner",
        "wrong_support",
        "truncated",
        "retire_template",
        "other_player_died",
        "foreign_owner",
        "invalid_scope",
        "different_life",
        "offscreen_arc",
    ],
)
def test_real_provider_and_atomic_review_on_synthetic_images(case):
    data, raw, images = _crowded_opening()
    report = propose_partial_opening(
        raw,
        data,
        surface=SimpleNamespace(distance_at=lambda p: 0),
        get_images=lambda times: {t: images[t] for t in times},
    )
    assert len(report["proposals"]) == 30
    providers = {PARTIAL: report}
    if case in ("unexplained_segment", "late_unexplained_segment", "other_player_died"):
        start = 20 if case == "late_unexplained_segment" else 3
        for tick in raw["observations"][start:]:
            tick["segment_id"] = 2
    if case == "other_player_died":
        for doc in (data, raw):
            for f in doc["frames"]:
                p = dict(
                    player_uid="other",
                    life_segment_id=0,
                    life_state="dead" if f["video_ms"] >= 300 else "alive",
                    observation_ids=[],
                )
                f["players"].append(p)
    if case == "broken_anchor":
        data["frames"][30]["players"][0]["break_before"] = True
    if case == "dead_seed":
        for f in raw["frames"][34:]:
            f["players"][3]["life_state"] = "dead"
    if case == "different_life":
        for doc in (data, raw):
            for f in doc["frames"][34:]:
                f["players"][0]["life_segment_id"] = 1
    if case == "cut_seed":
        for f in raw["frames"][34:]:
            f["validity"] = {"cut": True}
    d = raw["observations"][3]["detections"][0]
    if case == "shared_center":
        d["shared_uids"] = ["b", "c"]
    if case == "foreign_owner":
        d["visual_identity_scores"] = {"b": 0.99}
    if case == "offscreen_arc":
        d["native_arc_evidence"] = {"player_uid": "b"}
    if case == "native_owner":
        raw["frames"][3]["players"][2]["observation_ids"] = ["a3"]
    if case == "wrong_support":
        data["frames"][17]["players"][0]["support_ids"] = ["unseen"]
    if case == "truncated":
        report["proposals"].pop(0)
        report["windows"][0]["start_ms"] = 100
        report["windows"][0]["samples"].pop(0)
        report["proposals"][0]["replacement"]["break_before"] = True
    if case == "retire_template":
        oid = report["windows"][0]["templates"]["c"][0]
        s = int(oid[1:])
        old = data["frames"][s]["players"][2]
        new = dict(
            old,
            identity_status="ambiguous",
            identity_candidates=["c"],
            position_source="interpolated",
            method="stationary_excursion_bracket",
            observation_ids=[],
            rejected_observation_ids=[oid],
            support_ids=["c0"],
        )
        providers["symbol-excursions"] = dict(
            proposals=[
                dict(video_ms=s * 100, player_uid="c", window_id=0, replacement=new)
            ]
        )
    if case == "invalid_scope":
        data["minimap_team_uid"] = "T"
    old = deepcopy(data)
    status = Decisions(data, None).alternatives(providers, native=raw)
    if case in ("ok", "other_player_died"):
        assert status["applied_cells"] == 30
    else:
        assert not status["applied_cells"]
        assert old == data


def _registered_opening():
    data, raw, images = _crowded_opening()
    reg = dict(rect=[0, 0, 200, 200], homography=[[0.5, 0, 0], [0, 0.5, 0], [0, 0, 1]])
    source = dict(
        registration=reg,
        avatar_diameter_px=16,
        map_id="m",
        roster=raw["roster"],
        media_sha256="m",
    )
    raw.update(map_uid="m", provenance={"media_sha256": "m"})
    data.update(map_uid="m", provenance={"upstream": {"media_sha256": "m"}})
    surface = SimpleNamespace(distance_at=lambda xy: 0)
    provider = propose_partial_opening(
        raw,
        data,
        source=source,
        surface=surface,
        get_images=lambda times: {t: images[t] for t in times},
    )
    assert len(provider["proposals"]) == 30
    return data, raw, provider, source, surface


@pytest.mark.parametrize(
    "case",
    [
        "ok",
        "no_peer",
        "retire_mask",
        "retire_late_neighbor",
        "pov_conflict",
        "outside",
        "bad_margin",
        "bad_exposure",
        "bad_cost",
        "invalid_hit",
        "false_projection",
        "roi",
        "template_owner",
        "anchor_owner",
    ],
)
def test_registered_opening_requires_an_intact_occluder_and_valid_scores(case):
    data, raw, report, source, surface = _registered_opening()
    sample = report["windows"][0]["samples"][0]
    providers = {PARTIAL: report}
    if case in ("retire_mask", "retire_late_neighbor"):
        i = 2 if case == "retire_mask" else 23
        old = data["frames"][i]["players"][1]
        assert f"b{i}" not in report["windows"][0]["templates"]["b"]
        new = dict(
            old,
            method="stationary_excursion_bracket",
            identity_status="ambiguous",
            position_source="interpolated",
            observation_ids=[],
            rejected_observation_ids=[f"b{i}"],
            support_ids=["b31", "b32"],
            position=[22.5, 65],
        )
        providers["symbol-excursions"] = dict(
            windows=[],
            proposals=[
                dict(video_ms=i * 100, player_uid="b", window_id=0, replacement=new)
            ],
        )
    if case == "no_peer":
        for f in data["frames"][:30]:
            f["players"][1].update(position=[70, 70], observation_ids=[])
    if case == "pov_conflict":
        raw["observations"][0]["detections"][0]["pov_uids"] = ["c"]
    if case == "outside":
        surface.distance_at = lambda p: 12 if p[0] < 30 else 0
    if case == "bad_margin":
        sample["margin"] = 9.9
    if case == "bad_exposure":
        sample["visible_px"] = 1
    if case == "bad_cost":
        sample["error"] = float("nan")
    if case == "invalid_hit":
        sample["detection_id"] = "unknown"
    if case == "false_projection":
        raw["observations"][0]["detections"][0]["center_px"][0] += 100
    if case == "roi":
        raw["observations"][0]["roi_px"] = [0, 0, 201, 200]
    if case in ("template_owner", "anchor_owner"):
        oid = (
            report["windows"][0]["templates"]["d"][0]
            if case == "template_owner"
            else "a30"
        )
        frames = raw["frames"][int(oid[1:])]["players"]
        frames[2]["observation_ids"] = [oid]
    before = deepcopy(data)
    receipt = Decisions(data, None).alternatives(
        providers, native=raw, source=source, surface=surface
    )
    if case == "ok":
        assert receipt["applied_cells"] == 30
    else:
        assert not receipt["applied_cells"]
        assert data == before
    if case.startswith("retire_"):
        assert receipt["window_decisions"] == {"conflicting_evidence": 2}
