"""Regression cases for the opt-in static map symbol experiment."""

from copy import deepcopy

import pytest

from src.vod_enrichment import trajectory_v2_evidence as evidence
from src.vod_enrichment.trajectory_static_marks import StaticMarks, recurrent_sites


def example():
    source = dict(asset_id="vod", map_uid="map", coordinate_space="plot_percent")
    ticks = [
        dict(
            video_ms=i * 250,
            round_uid="round",
            view_valid=True,
            detections=[
                dict(
                    detection_id=str(i),
                    center_plot=[14, 29],
                    detector_score=0.4,
                    visual_identity_scores={"a": 0.08, "b": 0.02},
                    identity_scores={"a": 0.08, "b": 0.02},
                )
            ],
        )
        for i in range(110)
    ]
    frames = [
        dict(
            video_ms=i * 1000,
            round_uid="round",
            view_valid=True,
            players=[
                dict(
                    player_uid="a",
                    position=xy,
                    observation_ids=[str(i * 4)],
                    life_state="alive",
                    life_segment_id=1,
                )
            ],
        )
        for i, xy in enumerate([[40, 50], [14, 29], [42, 51], [14, 29], [44, 52]])
    ]
    source["roster"] = [dict(player_uid=p) for p in ("a", "b", "c")]
    provenance = dict(media_sha256="media")
    raw = dict(
        source, observations=ticks, frames=deepcopy(frames), provenance=provenance
    )
    route = dict(source, frames=frames, provenance=dict(upstream=provenance.copy()))
    return raw, route


def test_repeat_rejects_only_the_implicated_portrait():
    raw, route = example()
    marks = StaticMarks(raw, route)
    assert len(marks.sites) == 1
    assert marks.reject_portrait("a", [14.1, 29])
    assert not marks.reject_portrait("b", [14.1, 29])
    assert not marks.reject_portrait("a", [17, 29])
    assert marks.report()["rejected_portraits"] == 1


@pytest.mark.parametrize(
    "case",
    [
        "once",
        "cut",
        "replay",
        "dead",
        "respawn",
        "displacement",
        "life",
        "different",
        "prior",
        "short",
        "strong",
        "invalid",
        "slow",
        "duplicate_times",
        "stationary",
    ],
)
def test_protected_examples(case):
    raw, route = example()
    frame = route["frames"][2]
    player = frame["players"][0]
    if case == "once":
        route["frames"] = route["frames"][:3]
    elif case == "cut":
        frame["cut"] = True
    elif case == "replay":
        frame["validity"] = dict(broadcast_replay=True)
    elif case == "dead":
        player["life_state"] = "dead"
    elif case == "respawn":
        player["verified_life_return"] = True
    elif case == "displacement":
        player["verified_displacement"] = True
    elif case == "life":
        player["life_segment_id"] = 2
    elif case == "different":
        player["player_uid"] = "b"
    elif case == "prior":
        player["observation_ids"] = []
    elif case == "short":
        raw["observations"] = raw["observations"][:99]
    elif case == "slow":
        for f in route["frames"]:
            f["video_ms"] *= 4
    elif case == "stationary":
        for f in route["frames"]:
            f["players"][0]["position"] = [14, 29]
    else:
        for tick in raw["observations"]:
            if case == "duplicate_times":
                tick["video_ms"] = 0
            elif case == "strong":
                tick["detections"][0]["visual_identity_scores"]["a"] = 0.95
            else:
                tick["detections"][0]["center_plot"][1] = float("nan")
    assert not recurrent_sites(raw, route)


def test_different_round_refused():
    raw, route = example()
    route["frames"][-1]["round_uid"] = "other"
    with pytest.raises(ValueError, match="round"):
        recurrent_sites(raw, route)


@pytest.mark.parametrize("nearby", [False, True])
def test_lookback_cannot_reinsert_or_reinforce_mark(monkeypatch, nearby):
    raw, route = example()
    marks = StaticMarks(raw, route)
    raw = dict(observations=[dict(video_ms=0, detections=[])])
    items = raw["observations"][0]["detections"]
    if nearby:
        items.append(dict(center_px=[20, 25], identity_scores={"a": 0.1}))
    before = deepcopy(items)
    monkeypatch.setattr(evidence, "unsupported_times", lambda *_: {0: {"a"}})
    match = dict(
        position=[14, 29],
        center_px=[20, 25],
        similarity=0.99,
        identity_margin=0.5,
        location_margin=0.5,
        exemplar=0,
    )
    bank = dict(
        frames=[dict(video_ms=0, matches={"a": match})], exemplars=[dict(support=[])]
    )
    monkeypatch.setattr(evidence.appearance, "search", lambda *args, **kwargs: bank)
    source = dict(avatar_diameter_px=15)
    evidence.supplement(
        raw, route, source, None, lookback=True, reject_portrait=marks.reject_portrait
    )
    assert items == before
    evidence.supplement(raw, route, source, None, lookback=True)
    assert items[0]["identity_scores"]["a"] == 0.99


def test_mask_preserves_pov_shared_and_other_players():
    raw, route = example()
    dets = [o["detections"][0] for o in raw["observations"]]
    dets[0]["named_pov_evidence"] = {"uid": "a"}
    dets[1]["shared_uids"] = ["a", "b"]
    before = deepcopy(dets[:2])
    marks = StaticMarks(raw, route)
    assert marks.report()["masked_votes"] == len(dets) - 2
    assert dets[:2] == before
    for key in ("identity_scores", "visual_identity_scores"):
        assert dets[2][key] == {"a": 0, "b": 0.02}


def test_a_second_confirmed_mark_cannot_take_over_a_displaced_player():
    raw, route = example()
    for tick in raw["observations"]:
        other = deepcopy(tick["detections"][0])
        other.update(
            center_plot=[75, 65], detection_id="other-" + other["detection_id"]
        )
        other["identity_scores"]["c"] = 0.04
        tick["detections"].append(other)
    for i, frame in enumerate(route["frames"]):
        other = deepcopy(frame["players"][0])
        other.update(
            player_uid="b",
            position=[75, 65] if i % 2 else [55, 40],
            observation_ids=["other-" + str(i * 4)],
        )
        frame["players"].append(other)
    marks = StaticMarks(raw, route)
    assert marks.reject_portrait("a", [75, 65])
    assert not marks.reject_portrait("c", [75, 65])
    assert raw["observations"][0]["detections"][1]["identity_scores"] == {
        "a": 0,
        "b": 0,
        "c": 0.04,
    }


def test_different_media_refused():
    raw, route = example()
    route["provenance"]["upstream"]["media_sha256"] = "another"
    with pytest.raises(ValueError, match="broadcast"):
        StaticMarks(raw, route)


def seeded_mark():
    raw, route = example()
    for p in raw["roster"]:
        p["team_uid"] = "blue" if p["player_uid"] == "a" else "red"
    route["frames"] = route["frames"][:2]
    raw["frames"] = []
    for i, tick in enumerate(raw["observations"]):
        d = tick["detections"][0]
        d["visual_team_uid"] = "red"
        f = dict(
            video_ms=tick["video_ms"], round_uid="round", view_valid=True, players=[]
        )
        if i in (4, 6, 8, 10):
            f["players"].append(
                dict(
                    player_uid="a",
                    position=[14, 29],
                    life_state="alive",
                    position_source="observed",
                    identity_status="assigned",
                    observation_ids=[str(i)],
                )
            )
        raw["frames"].append(f)
    source = dict(
        registration=dict(
            rect=[0, 0, 400, 400], homography=[[0.25, 0, 0], [0, 0.25, 0], [0, 0, 1]]
        ),
        avatar_diameter_px=18,
        media_sha256="media",
    )
    return raw, route, source


def test_template_mask_is_player_specific_and_propagates_to_native_vote_guard():
    raw, route, source = seeded_mark()
    native = deepcopy(raw["observations"])
    assert not recurrent_sites(raw, route)
    marks = StaticMarks(raw, route, template_source=source)
    marks.protect_native(native)
    assert marks.excluded_seeds == {"4", "6", "8", "10"}
    assert marks.sites[0]["arrivals"] == 1 and marks.sites[0]["departures"] == 0
    assert marks.reject_portrait("a", [14, 29])
    assert not marks.reject_portrait("b", [14, 29])
    for frame in raw["observations"]:
        d = frame["detections"][0]
        assert d["visual_identity_scores"] == {"a": 0.0, "b": 0.02}
        assert d["identity_scores"] == d["visual_identity_scores"]
    for frame in native:
        d = frame["detections"][0]
        assert d["suppressed_uids"] == ["a"]
        assert d["visual_identity_scores"]["a"] == 0.08


@pytest.mark.parametrize(
    "case",
    [
        "two",
        "named",
        "arc",
        "shared",
        "too_many_friendly",
        "no_jump",
        "scoped",
        "no_team",
        "cut",
        "wrong_media",
    ],
)
def test_template_guard_refuses_unreliable_seed_groups(case):
    raw, route, source = seeded_mark()
    if case == "two":
        for i in (8, 10):
            raw["frames"][i]["players"] = []
    elif case in ("named", "arc", "shared"):
        for i in (4, 6):
            d = raw["observations"][i]["detections"][0]
            d[
                {
                    "named": "named_pov_evidence",
                    "arc": "native_arc_evidence",
                    "shared": "shared_uids",
                }[case]
            ] = ["a"]
    elif case == "too_many_friendly":
        for o in raw["observations"][:30]:
            o["detections"][0]["visual_team_uid"] = "blue"
    elif case == "no_jump":
        route["frames"][0]["players"][0]["position"] = [13, 30]
    elif case == "scoped":
        raw["minimap_team_uid"] = "blue"
    elif case == "no_team":
        raw["roster"][0].pop("team_uid")
    elif case == "cut":
        route["frames"][1]["cut"] = True
    elif case == "wrong_media":
        source["media_sha256"] = "different"
        with pytest.raises(ValueError, match="source"):
            StaticMarks(raw, route, template_source=source)
        return
    old = deepcopy(raw)
    assert not StaticMarks(raw, route, template_source=source).sites
    assert raw == old


def test_independent_crossing_survives_seed_filter():
    raw, route, source = seeded_mark()
    live = raw["observations"][8]["detections"][0]
    live.update(
        visual_team_uid="blue",
        detector_score=0.98,
        identity_scores={"a": 0.95},
        visual_identity_scores={"a": 0.95},
    )
    raw["observations"][9]["detections"].append(
        dict(live, detection_id="next", center_plot=[16, 29])
    )
    marks = StaticMarks(raw, route, template_source=source)
    assert marks.excluded_seeds == {"4", "6", "10"}
    assert marks.sites[0]["protected_crossings"] == ["8"]
    assert live["identity_scores"] == {"a": 0.95}


def test_a_jump_on_one_site_cannot_remove_a_stationary_player_elsewhere():
    raw, route, source = seeded_mark()
    for i, o in enumerate(raw["observations"]):
        d = dict(
            deepcopy(o["detections"][0]), center_plot=[70, 70], detection_id=f"other{i}"
        )
        if i in (64, 66):
            d.update(
                visual_team_uid="blue",
                detector_score=0.95,
                identity_scores={"a": 0.98},
                visual_identity_scores={"a": 0.98},
            )
            raw["frames"][i]["players"] = [
                dict(
                    raw["frames"][4]["players"][0],
                    position=[70, 70],
                    observation_ids=[f"other{i}"],
                )
            ]
        o["detections"].append(d)
    marks = StaticMarks(raw, route, template_source=source)
    assert marks.excluded_seeds == {"4", "6", "8", "10"}
    assert not marks.reject_portrait("a", [70, 70])
    assert raw["observations"][64]["detections"][1]["identity_scores"] == {"a": 0.98}


@pytest.mark.parametrize("case",["confirmed","short","near","reused","other","cut","weak","unbalanced","displacement","missing_seed","duplicated_time"])
def test_a_separate_mark_needs_sustained_same_carrier_contradiction(case):
    raw,route,source=seeded_mark()
    for i,tick in enumerate(raw["observations"]):
        did=f"other{i}"
        det=dict(deepcopy(tick["detections"][0]),center_plot=[70,70],detection_id=did)
        tick["detections"].append(det)
        if i in (64,66,68) and not (i==68 and case=="missing_seed"):
            raw["frames"][i]["players"]=[dict(raw["frames"][4]["players"][0],position=[70,70],observation_ids=[did])]
    samples={}
    times=[15800,15900,16000,16100]
    if case=="short":
        times=times[1:]
    elif case=="unbalanced":
        times=[15700,15800,15900,16000]
    elif case=="duplicated_time":
        times=[15800,16000,16100,16100]
    for t in times:
        f=deepcopy(route["frames"][1])
        f["video_ms"]=t
        f["players"][0]["observation_ids"]=[]
        samples[str(t)]=dict(method="named_hud_and_minimap_spike",video_ms=t,
                             player_uid="a",hud_badge_score=.89,center=[25,30],radius_percent=5,
                             evidence_ids=[f"hud-{t}"])
        if t==16000:
            if case=="near":
                samples[str(t)]["center"]=[70,70]
            elif case=="reused":
                samples[str(t)]["evidence_ids"]=["hud-15800"]
            elif case=="other":
                samples[str(t)]["player_uid"]="b"
            elif case=="cut":
                f["cut"]=True
            elif case=="weak":
                samples[str(t)]["hud_badge_score"]=.2
            elif case=="displacement":
                f["players"][0]["verified_displacement"]=True
        route["frames"].append(f)
    raw["spike_carrier_samples"]=samples
    marks=StaticMarks(raw,route,template_source=source)
    assert marks.reject_portrait("a",[14,29])
    assert marks.reject_portrait("a",[70,70])==(case=="confirmed")
    if case=="confirmed":
        second=next(m for m in marks.sites if m.get("carrier_contradiction"))
        assert second["seed_ids"]==["other64","other66","other68"]
        assert second["arrivals"]==second["departures"]==0
