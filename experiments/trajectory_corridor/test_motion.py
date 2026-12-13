"""Synthetic round boundaries and counterexamples for the opt-in motion pass."""

from copy import deepcopy
import pytest

from . import excursions, reacquire
from .alternatives import duplicate, fragments
from .motion import candidates
from .paired import check, matching_events
from .repair import solve
from .revised import anchor_blend
from .test_excursions import Floor, fixture


def test_long_false_vote_respects_native_boundaries(monkeypatch):
    monkeypatch.setattr(excursions, "registered_artwork", lambda _: Floor())
    raw, route = fixture()
    # A single island far outside two credible runs with a slow return.
    for row in (raw, route):
        for frame in row["frames"]:
            frame["video_ms"] *= 3
    for o in raw["observations"]:
        o["video_ms"] *= 3
    before = deepcopy(route)
    audit = excursions.repair_excursions(raw, route, {}, propose=candidates)
    assert audit[0]["status"] == "applied"
    check(route, audit)
    assert route["frames"][30]["players"][0]["position"] == pytest.approx([22, 30])
    for flag in ("life", "cut", "invalid", "conflict"):
        trial = deepcopy(before)
        f = trial["frames"][30]
        if flag == "life":
            f["players"][0]["life_state"] = "dead"
        elif flag == "cut":
            f["validity"] = {"cut": True}
        elif flag == "invalid":
            f["view_valid"] = False
        else:
            f["players"][0]["identity_conflict"] = True
        saved = deepcopy(trial)
        excursions.repair_excursions(raw, trial, {}, propose=candidates)
        assert saved == trial


def test_real_turn_near_the_flanks_is_kept():
    _, route = fixture()
    states = [f["players"][0] for f in route["frames"]]
    for i in [29, 30, 31]:
        states[i]["position"] = [22, 32]
    assert not list(candidates(states, [f["video_ms"] for f in route["frames"]]))


def test_endpoint_blend_needs_one_bracket_and_smooth_seams():
    times = list(range(0, 4001, 100))
    prior = [
        dict(
            position=[20 + 0.1 * i, 20],
            support_ids=["a", "b"],
            method="v2_bracket",
            position_source="interpolated",
        )
        for i in range(len(times))
    ]
    current = deepcopy(prior)
    for i in range(1, 10):
        current[i]["position"] = [20 + 0.4 * min(i, 10 - i), 20]
    out = anchor_blend(times, prior, current, Floor())
    assert len(out) == 39
    assert prior[5]["position"][0] < out[4][0] < current[5]["position"][0]
    assert out[-1] == current[-2]["position"]
    assert not anchor_blend(times, prior, current, None)
    current[-1]["position"] = [80, 80]
    assert not anchor_blend(times, prior, current, Floor())
    current[-1] = prior[-1]
    prior[5]["support_ids"] = ["a", "other"]
    assert not anchor_blend(times, prior, current, Floor())


def node(x):
    return [x, 10], str(x), None, False


def test_multiple_start_options_require_a_path_to_fixed_end():
    assert solve([(0, [node(80), node(20)]), (100, [node(21)])])[0][1] == [20, 10]
    assert not solve([(0, []), (100, [node(21)])])


def test_simultaneous_votes_need_separation_and_duration():
    groups = [list(range(25)), list(range(30, 44))]
    ts = [i * 100 for i in range(44)]
    states = [
        dict(
            position=[min(40, 20 + i), 10] if i < 25 else [20, 10],
            observation_ids=[str(i)],
        )
        for i in range(44)
    ]
    obs = {}
    for i in range(19, 23):
        common = dict(
            visual_identity_scores={"p": 0.94}, visual_team_uid="A", detector_score=0.92
        )
        ds = [
            dict(common, detection_id=str(i), center_plot=states[i]["position"]),
            dict(common, detection_id="alt" + str(i), center_plot=[20, 10]),
        ]
        obs[ts[i]] = dict(detections=ds)
    assert len(list(duplicate(groups, ts, states, obs, "p", "A"))) == 1
    obs[ts[19]]["detections"][1]["visual_team_uid"] = "B"
    assert not list(duplicate(groups, ts, states, obs, "p", "A"))


def test_fragmented_portraits_require_weak_centers():
    groups = [list(range(11)), [17, 18], [25, 26], list(range(33, 44))]
    times = [100 * i for i in range(44)]
    states = [
        dict(
            position=[50 if i in groups[1] else 70 if i in groups[2] else 20, 30],
            observation_ids=[str(i)],
            position_source="observed",
        )
        for i in range(44)
    ]
    obs = {
        t: dict(
            detections=[
                dict(detection_id=str(i), detector_score=0.49 if 10 < i < 33 else 0.95)
            ]
        )
        for i, t in enumerate(times)
    }
    assert list(fragments(groups, times, states, obs)) == [
        (10, 33, "fragmented", set())
    ]
    obs[1700]["detections"][0]["detector_score"] = 0.96
    assert not list(fragments(groups, times, states, obs))
    del obs[1700]
    assert not list(fragments(groups, times, states, obs))


def approach_fixture():
    raw, route = fixture()
    raw["observations"] = []
    for i, f in enumerate(route["frames"]):
        p = f["players"][0]
        weak = i == 10
        direct = weak or i >= 30
        p.update(
            position=[65, 30] if i < 30 else [20, 30],
            method="v2_track_assignment" if direct else "v2_last_or_next_location",
            position_source="observed" if direct else "prior_only",
            observation_ids=[str(i)] if direct else [],
            support_ids=["10"] if i < 10 else ["30"],
        )
        ds = [
            dict(
                detection_id=str(i) if i >= 30 else "h" + str(i),
                center_plot=[20, 30],
                visual_team_uid="A",
                detector_score=0.91,
                visual_identity_scores={"u": 0.45},
            )
        ]
        if weak:
            ds.append(
                dict(
                    detection_id="10",
                    center_plot=[65, 30],
                    visual_team_uid="A",
                    detector_score=0.29,
                )
            )
        raw["observations"].append(
            dict(video_ms=f["video_ms"], view_valid=True, detections=ds)
        )
    return raw, route


@pytest.mark.parametrize(
    "case",
    ["ok", "strong", "cut", "pov", "no-alternative", "disconnected", "life", "off-map"],
)
def test_one_sided_reacquisition_requires_visual_support_and_validity(
    monkeypatch, case
):
    raw, route = approach_fixture()
    monkeypatch.setattr(
        reacquire,
        "registered_artwork",
        lambda _: None if case == "off-map" else Floor(),
    )
    if case == "strong":
        raw["observations"][10]["detections"][-1]["detector_score"] = 0.91
    if case == "cut":
        raw["observations"][7]["cut"] = True
    if case == "pov":
        raw["minimap_team_uid"] = "A"
    if case == "life":
        route["frames"][22]["players"][0]["life_segment_id"] = "returned"
    if case == "no-alternative":
        for o in raw["observations"]:
            o["detections"][0]["visual_identity_scores"] = {}
    if case == "disconnected":
        for o in raw["observations"][12:20]:
            o["detections"] = []
    before = deepcopy(route)
    audit = reacquire.repair_reacquisition(raw, route, {})
    if case != "ok":
        assert before == route
        return
    assert audit[0]["status"] == "applied"
    assert audit[0]["replaced_direct"] == 1
    assert route["frames"][30:] == before["frames"][30:]
    check(route, audit)
    p = route["frames"][10]["players"][0]
    assert p["position"] == [20, 30] and p["observation_ids"] == []
    assert (
        p["identity_status"] == "ambiguous" and p["position_source"] == "extrapolated"
    )
    assert p["support_ids"] == ["h10", "h11"]


def test_ocr_noise_never_extends_to_identity_or_clock():
    x = dict(video_ms=1000, readings=[dict(name="alpha", ocr_score=0.9281)])

    def match(**kw):
        return matching_events([x], [dict(x, readings=[dict(x["readings"][0], **kw)])])

    assert match(ocr_score=0.9282)
    assert not match(ocr_score=0.9283)
    assert not match(name="beta", ocr_score=0.9282)
    assert not matching_events([x], [dict(x, video_ms=1001)])
