"""Measured residual centers can disprove a straight, long V2 interpolation."""

from copy import deepcopy

import pytest

from src.vod_enrichment.trajectory_long_bridge import repair
from test_trajectory_sustained import Floor, example


def fixture(*, gap=False):
    raw, routes, source = example()
    template = routes["frames"][0]
    frames, observations = [], []
    for i in range(121):
        t = i * 100
        frame = deepcopy(template)
        frame["video_ms"] = t
        detections = []
        dx = max(0, 12 - abs(60 - i) * 0.24)
        for p in frame["players"]:
            u = p["player_uid"]
            xy = [20 + dx, 30 + 2 * (u == "peer")]
            oid = f"{u}-{t}"
            p.update(position=xy, observation_ids=[oid])
            scores = {u: 0.95}
            if u == "target" and 10 < i < 110:
                p.update(
                    position=[20, 30],
                    identity_status="ambiguous",
                    method="v2_bracket",
                    position_source="interpolated",
                    observation_ids=[],
                    support_ids=["target-1000", "target-11000"],
                    break_before=i == 11,
                )
                if gap and 45 <= i <= 75:
                    continue
                scores = {u: 0.1, "peer": 0.4}
            detections.append(
                dict(
                    detection_id=oid,
                    center_plot=xy,
                    detector_score=0.95,
                    visual_identity_scores=scores,
                    visual_team_uid="B" if u == "opponent" else "A",
                )
            )
        frames.append(frame)
        observations.append(dict(video_ms=t, view_valid=True, detections=detections))
    raw.update(frames=deepcopy(frames), observations=observations)
    for f in raw["frames"]:
        f["players"][0].pop("break_before", None)
    routes["frames"] = frames
    return raw, routes, source


@pytest.mark.parametrize("gap", [True, False])
def test_preserves_observations_and_replaces_only_bracket(gap):
    raw, routes, source = fixture(gap=gap)
    old = deepcopy(routes)
    original = deepcopy(raw)
    rec = repair(raw, routes, source, surface=Floor())
    assert rec["applied_cells"] == 99
    assert rec["windows"][0]["status"] == "accepted"
    assert raw == original
    for i, frame in enumerate(routes["frames"]):
        before = old["frames"][i]
        if not 10 < i < 110:
            assert frame == before
            continue
        assert frame["players"][1:] == before["players"][1:]
        p = frame["players"][0]
        assert p["break_before"] is (i == 11)
        assert p["identity_status"] == "ambiguous" and not p["observation_ids"]
        assert p["method"] == "long_bridge_estimate"
        assert p["position_source"] == "extrapolated"
        assert {"target-1000", "target-11000"} <= set(p["support_ids"])
        if i == 60:
            assert p["position"][0] > 29
            assert "peer-6000" in p["support_ids"]
            if gap:
                assert p["position"][1] == 32
    assert repair(raw, routes, source, surface=Floor())["applied_cells"] == 0


@pytest.mark.parametrize(
    "case",
    [
        "fork",
        "claimed",
        "isolated",
        "ambiguous_peer",
        "named",
        "existing",
        "missing_anchor",
        "weak",
        "raw_cut",
        "human",
        "raw_return",
        "raw_break",
        "return",
        "death",
        "segment",
        "guide_cut",
        "guide_death",
        "movement",
        "identity",
        "prior",
        "far",
        "carrier",
        "source",
    ],
)
def test_long_bridge_requires_uncontested_path_and_intact_boundaries(case):
    raw, routes, source = fixture(gap=case.startswith("guide"))
    ticks = raw["observations"]
    fs = routes["frames"]
    p = fs[60]["players"][0]
    if case == "fork":
        for i in range(11, 110):
            d = ticks[i]["detections"][0]
            ticks[i]["detections"].append(
                dict(d, detection_id=f"fork-{i}", center_plot=[d["center_plot"][0], 34])
            )
    elif case == "claimed":
        fs[-1]["players"][1]["identity_support_ids"] = [
            f"target-{i * 100}" for i in range(11, 110)
        ]
    elif case == "isolated":
        for i in range(11, 110):
            if i % 5:
                ticks[i]["detections"].pop(0)
    elif case == "ambiguous_peer":
        for i in range(11, 110):
            ticks[i]["detections"][1]["visual_identity_scores"] = {"peer": 0.3}
    elif case == "named":
        ticks[60]["detections"][0]["named_pov_evidence"] = {"player_uid": "target"}
    elif case == "existing":
        p["observation_ids"] = ["target-6000"]
    elif case == "missing_anchor":
        ticks[10]["detections"].pop(0)
    elif case == "weak":
        for tick in ticks:
            tick["detections"][0]["visual_identity_scores"] = {"target": 0.2}
    elif case == "raw_cut":
        raw["frames"][60]["cut"] = True
    elif case == "human":
        p["provenance"] = {"human_confirmed": True}
    elif case == "raw_return":
        raw["frames"][60]["players"][0]["verified_life_return"] = True
    elif case == "raw_break":
        raw["frames"][60]["players"][0]["break_before"] = True
    elif case == "return":
        p["verified_life_return"] = True
    elif case == "death":
        p["life_state"] = "dead"
    elif case == "segment":
        p["life_segment_id"] = 2
    elif case == "guide_cut":
        fs[60]["players"][1]["break_before"] = True
    elif case == "guide_death":
        fs[60]["players"][1]["life_state"] = "dead"
    elif case == "movement":
        p["verified_displacement"] = True
    elif case == "identity":
        p["identity_conflict"] = True
    elif case == "prior":
        p["rejected_prior_id"] = "target-6000"
    elif case == "far":
        ticks[60]["detections"].append(
            dict(
                ticks[60]["detections"][0],
                detection_id="far",
                center_plot=[65, 65],
                visual_identity_scores={"target": 0.99},
            )
        )
    elif case == "carrier":
        raw["spike_carrier_samples"] = {
            str(t): dict(
                video_ms=t,
                player_uid="target",
                method="named_hud_and_minimap_spike",
                hud_badge_score=0.9,
                center=[75, 75],
                radius_percent=3,
                evidence_ids=[f"badge-{t}"],
            )
            for t in [5000, 5200, 5400]
        }
    elif case == "source":
        source["media_sha256"] = "other"
    before = deepcopy(routes)
    assert repair(raw, routes, source, surface=Floor())["applied_cells"] == 0
    assert routes == before
