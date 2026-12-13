"""Surface exclusions require both a disputed anchor and an independent reacquisition."""

from copy import deepcopy

import pytest

from src.vod_enrichment.trajectory_surface_evidence import exclude_surface_anchors


class Floor:
    def distance_at(self, xy):
        return max(xy[0] - 90, 0)


def sample():
    roster = [
        dict(player_uid="a", team_uid="red"),
        dict(player_uid="b", team_uid="blue"),
    ]
    stamp = dict(media_sha256="sig")
    source = dict(stamp, roster=roster, map_id="m")
    fixed = dict(
        asset_id="s", map_uid="m", coordinate_space="plot_percent", roster=roster
    )
    raw = dict(fixed, provenance=stamp, observations=[], frames=[])
    base = dict(fixed, provenance=dict(upstream=stamp), frames=[])
    for i in range(10):
        t = 100 * i
        f = dict(video_ms=t, view_valid=True, round_uid="r")
        ps = [
            dict(
                player_uid=u,
                life_state="alive",
                life_segment_id=0,
                observation_ids=[],
                position=None,
                position_source=None,
                identity_status="unassigned",
            )
            for u in ("a", "b")
        ]
        raw["frames"].append(dict(f, players=deepcopy(ps)))
        obs = dict(f, segment_id=1, cut=False, detections=[])
        raw["observations"].append(obs)
        base["frames"].append(dict(f, players=ps))

        def det(oid, x, owner="a"):
            d = dict(
                detection_id=oid,
                center_plot=[x, 46],
                detector_score=0.88,
                visual_team_uid="red" if owner == "a" else "blue",
                visual_identity_scores={owner: 0.91},
                identity_scores={owner: 0.91},
            )
            obs["detections"].append(d)
            return d

        if i in (1, 2, 3, 7, 8):
            m = det(f"q{i}", 97 if i < 4 else 65)
            ps[0].update(
                position=m["center_plot"],
                method="v2_track_assignment",
                observation_ids=[m["detection_id"]],
                identity_status="assigned",
                position_source="observed" if i == 2 else "tracked",
            )
        if i == 4:
            det("extra", 96)
            det("close", 94)
            p = det("foreign", 99, "b")
            ps[1].update(position=p["center_plot"], observation_ids=["foreign"])
    return raw, base, source


def run(inputs):
    return exclude_surface_anchors(*inputs, surface=Floor())


def test_background_duplicates_cannot_take_over_the_rejected_anchor():
    inputs = sample()
    raw, base, src = inputs
    old_base = deepcopy(base)
    old_frames = deepcopy(raw["frames"])
    windows = run(inputs)
    assert len(windows) == 1
    assert windows[0]["anchor_ids"] == ["q1", "q2", "q3"]
    assert windows[0]["reacquired_ms"] == [700, 800]
    assert windows[0]["suppressed_ids"] == ["q1", "q2", "q3", "extra"]
    assert base == old_base and raw["frames"] == old_frames
    for o in raw["observations"]:
        for d in o["detections"]:
            expected = (
                ["a"] if d["detection_id"] in windows[0]["suppressed_ids"] else []
            )
            assert d.get("suppressed_uids", []) == expected and d.get("identity_scores")


@pytest.mark.parametrize(
    "cause",
    [
        "lost_status",
        "no_direct",
        "no_repeat",
        "cut",
        "replay",
        "different_view",
        "single_team",
        "wrong_source",
        "missing_owner",
        "overlap",
        "dead",
        "human",
        "return",
        "relocation",
        "nameplate",
        "shared",
        "badge",
        "away",
        "weak_team",
        "other_segment",
        "protected_anchor",
        "no_surface",
    ],
)
def test_unsupported_exclusion_abstains_atomically(cause):
    inputs = sample()
    raw, base, src = inputs
    anchor = base["frames"][2]["players"][0]
    guard = base["frames"][5]["players"][0]
    tick = raw["observations"][2]
    d = tick["detections"][0]
    if cause == "lost_status":
        anchor["identity_status"] = "ambiguous"
    if cause == "no_direct":
        anchor["position_source"] = "tracked"
    if cause == "no_repeat":
        base["frames"][8]["players"][0]["observation_ids"] = []
    if cause == "cut":
        raw["observations"][5]["cut"] = True
    if cause == "replay":
        base["frames"][4]["validity"] = dict(broadcast_replay=True)
    if cause == "different_view":
        raw["observations"][4]["segment_id"] = 2
    if cause == "single_team":
        raw["minimap_team_uid"] = "red"
    if cause == "wrong_source":
        src["media_sha256"] = "wrong"
    if cause == "missing_owner":
        anchor["observation_ids"] = ["missing"]
    if cause == "overlap":
        base["frames"][2]["players"][1]["observation_ids"] = ["q2"]
    if cause == "dead":
        guard["life_state"] = "dead"
    if cause == "human":
        guard["provenance"] = dict(human_confirmed=True)
    if cause == "return":
        raw["frames"][4]["players"][0]["verified_life_return"] = True
    if cause == "relocation":
        guard["verified_displacement"] = True
    if cause == "nameplate":
        d["named_pov_evidence"] = {"player_uid": "a"}
    if cause == "shared":
        d["shared_uids"] = ["a"]
    if cause == "badge":
        raw["spike_carrier_samples"] = {"100": dict(player_uid="a", video_ms=100)}
    if cause == "away":
        base["frames"][8]["players"][0]["position"][0] = 78
    if cause == "weak_team":
        raw["observations"][7]["detections"][0]["visual_team_uid"] = None
    if cause == "other_segment":
        guard["life_segment_id"] = 1
    if cause == "protected_anchor":
        d["suppressed_uids"] = ["a"]
    before = deepcopy(raw)
    assert (
        exclude_surface_anchors(
            *inputs, surface=None if cause == "no_surface" else Floor()
        )
        == []
    )
    assert raw == before


def test_no_suppression_beyond_the_disputed_neighborhood():
    inputs = sample()
    obs = inputs[0]["observations"]
    dup = obs[4]["detections"][0]
    obs[4]["detections"].append(dict(dup, detection_id="far", center_plot=[96, 66]))
    obs[6]["detections"].append(dict(dup, detection_id="late"))
    assert run(inputs)[0]["suppressed_ids"] == ["q1", "q2", "q3", "extra"]
    for tick in (obs[4], obs[6]):
        assert "suppressed_uids" not in tick["detections"][-1]


@pytest.mark.parametrize(
    "defect", ["badge_in_gap", "circular", "low_vote", "unassigned"]
)
def test_ambiguous_or_dependent_return_preserves_the_entire_track(defect):
    inputs = sample()
    raw, base, _ = inputs
    if defect == "badge_in_gap":
        raw["spike_carrier_samples"] = {"600": dict(player_uid="a", video_ms=600)}
    for i in (7, 8):
        p = base["frames"][i]["players"][0]
        if defect == "circular":
            p["identity_support_ids"] = ["q2"]
        if defect == "low_vote":
            raw["observations"][i]["detections"][0]["visual_identity_scores"] = {
                "a": 0.02
            }
        if defect == "unassigned":
            p["identity_status"] = "ambiguous"
    before = deepcopy(raw)
    assert run(inputs) == []
    assert raw == before
