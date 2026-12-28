"""Native time, attribution and publication checks for the offline reviewer."""

from copy import deepcopy
from hashlib import sha256

import orjson
import pytest

from . import opening_contacts, recovery_review as review


def scene(*, prior=False):
    roster = [
        dict(player_uid=u, team_uid="A", agent=a)
        for u, a in [("u", "sage"), ("v", "neon")]
    ]
    frames = []
    ticks = []
    for i in range(30):
        xy = [20 + i / 20, 40]
        arrived = i >= 22

        def player(uid, pos, source):
            return dict(
                player_uid=uid,
                life_state="alive",
                position=pos,
                position_source=source,
                observation_ids=[uid + str(i)] if source == "observed" else [],
                identity_status="assigned" if source == "observed" else "ambiguous",
                method="v2_track_assignment"
                if source == "observed"
                else "v2_last_or_next_location",
            )

        target = player(
            "u",
            xy if arrived else [80, 80],
            "observed" if arrived else ("prior_only" if prior else "tracked"),
        )
        frames.append(
            dict(
                round_uid="m-r001",
                video_ms=i * 80,
                view_valid=True,
                players=[target, player("v", xy, "observed")],
            )
        )

        def detection(location, name):
            return dict(
                detection_id=name + str(i),
                center_plot=location,
                visual_team_uid="A",
                detector_score=0.9,
                visual_identity_scores={"u": 0.96},
            )

        detections = [detection(xy, "u")] if i >= (21 if prior else 8) else []
        if prior:
            detections.append(detection([80, 80], "static"))
        ticks.append(
            dict(
                round_uid="m-r001",
                video_ms=i * 80,
                view_valid=True,
                detections=detections,
            )
        )
    prov = dict(media_sha256="media", matched_replay_positions_used=False)
    raw = dict(
        provenance=prov,
        observations=ticks,
        frames=deepcopy(frames),
        roster=roster,
        map_uid="m",
    )
    route = dict(
        provenance=dict(upstream=prov.copy()), frames=frames, roster=roster, map_uid="m"
    )
    source = dict(map_id="m", roster=roster, map_name="ascent", media_sha256="media")
    return raw, route, source


@pytest.mark.parametrize("prior", [True, False])
def test_separation_preserves_anchor_and_inputs(prior):
    args = scene(prior=prior)
    before = deepcopy(args)
    (w,) = opening_contacts.proposals(*args)
    assert w["points"][0]["video_ms"] == (0 if prior else 640)
    assert w["points"][-1]["video_ms"] == 1680
    assert w["peer_frames"] == (21 if prior else 0)
    assert w["guide"] == ("v" if prior else None)
    assert args == before


@pytest.mark.parametrize(
    "cause",
    [
        "cut",
        "dead",
        "movement",
        "mirror",
        "owned",
        "competing",
        "assigned",
        "bind",
        "brief",
    ],
)
def test_abstain(cause):
    raw, route, source = scene()
    frames = route["frames"]
    ticks = raw["observations"]
    if cause == "cut":
        frames[15]["cut"] = True
    if cause == "dead":
        frames[15]["players"][0]["life_state"] = "dead"
    if cause == "movement":
        raw["visual_relocations"] = [dict(player_uid="u", video_ms=880)]
    if cause == "mirror":
        for tick in ticks[8:]:
            tick["detections"][0]["visual_team_uid"] = "B"
    if cause == "owned":
        frames[19]["players"][1]["observation_ids"] = ["u19"]
    if cause == "competing":
        ticks[20]["detections"] *= 2
    if cause == "assigned":
        frames[16]["players"][0]["identity_status"] = "assigned"
    if cause == "bind":
        source["map_name"] = "Bind"
    if cause == "brief":
        for tick in ticks[:18]:
            tick["detections"] = []
    assert not opening_contacts.proposals(raw, route, source)


def test_prior_needs_surviving_false_target_and_continuous_guide():
    raw, route, source = scene(prior=True)
    raw["possible_visual_relocations"] = [dict(player_uid="v", video_ms=400)]
    assert not opening_contacts.proposals(raw, route, source)
    raw["possible_visual_relocations"] = []
    for tick in raw["observations"][22:]:
        tick["detections"].pop()
    assert not opening_contacts.proposals(raw, route, source)


def point(t, x=20):
    return dict(video_ms=t, position=[x, 40])


def window(*points):
    return dict(player_uid="u", points=list(points))


def test_conflicting_windows_rejected_whole_even_if_last_two_agree():
    _, route, _ = scene()
    windows = [
        window(point(0), point(80)),
        window(point(80, 30)),
        window(point(80, 30), point(160)),
    ]
    single = window(point(240))
    for order in (windows, windows[::-1]):
        assert review.resolve(route, [*order, single]) == dict(
            accepted=[single], conflicts=order
        )


@pytest.mark.parametrize(
    "points",
    [
        [],
        [point(2)],
        [point(80), point(80)],
        [point(80, True)],
        [point(80, 101)],
        [point(80, float("nan"))],
    ],
)
def test_bad_points(points):
    with pytest.raises(ValueError):
        review.resolve(scene()[1], [window(*points)])


@pytest.mark.parametrize(
    "cause",
    [
        "unsynced",
        "leak",
        "route_leak",
        "wrong_media",
        "wrong_round",
        "duplicate_tick",
        "dead",
        "cut",
    ],
)
def test_fail_closed(cause, monkeypatch):
    raw, route, src = scene()
    monkeypatch.setattr(review, "RULES", (opening_contacts,))
    if cause == "unsynced":
        raw["frames"][10]["video_ms"] += 1
    if cause == "leak":
        raw["provenance"]["matched_replay_positions_used"] = True
    if cause == "route_leak":
        route["provenance"]["matched_replay_positions_used"] = True
    if cause == "wrong_media":
        src["media_sha256"] = "other"
    if cause == "wrong_round":
        raw["observations"][2]["round_uid"] = "other"
    if cause == "duplicate_tick":
        raw["observations"][3]["video_ms"] = 160
    if cause in ("dead", "cut"):
        if cause == "dead":
            route["frames"][1]["players"][0]["life_state"] = "dead"
        else:
            route["frames"][1]["cut"] = True
        with pytest.raises(ValueError):
            review.resolve(route, [window(point(80))])
    else:
        with pytest.raises(ValueError):
            review.review(raw, route, src, "m-r001")


def test_export_checks_receipt_and_never_replaces_an_existing_review(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(review, "RULES", (opening_contacts,))
    raw, route, source = scene()
    config = tmp_path / "config.json"
    output = tmp_path / "review.json"
    config.write_bytes(orjson.dumps({"sources": {"m": source}}))
    (tmp_path / "raw.json").write_bytes(orjson.dumps(raw))
    data = orjson.dumps(route)
    (tmp_path / "routes.json").write_bytes(data)
    receipt = dict(
        pipeline="v2",
        round_uid="m-r001",
        config_sha256=sha256(config.read_bytes()).hexdigest(),
        media_sha256="media",
        routes_sha256=sha256(data).hexdigest(),
    )
    (tmp_path / "receipt.json").write_bytes(orjson.dumps(receipt))
    assert review.export(tmp_path, config, output)["accepted"] == 1
    assert (tmp_path / "routes.json").read_bytes() == data
    assert "carrier_evidence" not in orjson.loads(output.read_bytes())
    assert "spatial_calibration" not in orjson.loads(output.read_bytes())
    carrier = review.carrier_marker.CarrierEvidence(
        "m-r001", "media", (0, 0, 200, 200), ((80, "u", [20, 40]),)
    )
    video = tmp_path / "recording.mp4"

    def capture(path, original, recording):
        assert path == video and original == raw and recording == source
        return carrier

    def proposals(*args, previous, carrier):
        assert len(previous["accepted"]) == 1 and carrier.media_sha256 == "media"
        return [dict(window(point(0)), rule="carrier_path")]

    monkeypatch.setattr(review.carrier_marker, "capture", capture)
    monkeypatch.setattr(review.carrier_path, "proposals", proposals)
    from . import spatial_calibration

    options = []

    def calibrate(original, solved, recording, model, *, previous, stabilize=False):
        options.append(stabilize)
        assert original == raw and solved == route and recording == source
        assert model == {"schema": "test"}
        assert previous["accepted"][-1]["rule"] == "carrier_path"
        return {("v", 160): [34, 48]}

    profile = tmp_path / "profile.json"
    profile.write_bytes(orjson.dumps({"schema": "test"}))
    monkeypatch.setattr(spatial_calibration, "calibrate", calibrate)
    refined = tmp_path / "refined.json"
    assert (
        review.export(
            tmp_path, config, refined, carrier_video=video, spatial_profile=profile
        )["accepted"]
        == 2
    )
    record = orjson.loads(refined.read_bytes())
    assert record["carrier_evidence"]["readings"] == [[80, "u", [20, 40]]]
    assert record["accepted"][-1]["rule"] == "carrier_path"
    assert record["spatial_calibration"] == dict(
        profile_sha256=sha256(profile.read_bytes()).hexdigest(),
        points=[dict(player_uid="v", video_ms=160, position=[34, 48])],
    )
    stable = tmp_path / "stable.json"
    with pytest.raises(ValueError, match="requires a spatial profile"):
        review.export(tmp_path, config, stable, stabilize_motion=True)
    assert not stable.exists()
    review.export(
        tmp_path,
        config,
        stable,
        carrier_video=video,
        spatial_profile=profile,
        stabilize_motion=True,
    )
    updated = orjson.loads(stable.read_bytes())
    assert options == [False, True]
    assert updated["spatial_calibration"].pop("method") == "motion_stabilized_v1"
    assert updated == record
    assert "invalidated_positions" not in updated
    invalid = [
        {"player_uid": "v", "video_ms": 240, "reason": "cross_round_interpolation"}
    ]

    def audit(original, solved, *, previous):
        assert original == raw and solved == route
        assert previous["accepted"][-1]["rule"] == "carrier_path"
        return invalid

    monkeypatch.setattr(review.cross_round_guard, "inspect_crossings", audit)
    checked = tmp_path / "guarded.json"
    review.export(
        tmp_path, config, checked, carrier_video=video, guard_round_crossings=True
    )
    assert orjson.loads(checked.read_bytes())["invalidated_positions"] == invalid
    from . import visual_calibration

    visual_output = tmp_path / "visual.json"
    with pytest.raises(ValueError, match="requires motion stabilization"):
        review.export(
            tmp_path,
            config,
            visual_output,
            spatial_profile=profile,
            visual_calibration=True,
        )
    flags = dict(
        carrier_video=video,
        spatial_profile=profile,
        stabilize_motion=True,
        visual_calibration=True,
        guard_round_crossings=True,
    )
    with pytest.raises(ValueError, match="visual calibration profile"):
        review.export(tmp_path, config, visual_output, **flags)
    assert not visual_output.exists()

    def refine(original, solved, media, frozen, *, previous):
        assert original == raw and solved == route and frozen == {"schema": "test"}
        assert previous["invalidated_positions"] == invalid
        assert previous["accepted"][-1]["rule"] == "carrier_path"
        return {("v", 160): [34.05, 48]}

    monkeypatch.setattr(visual_calibration, "calibrate", refine)
    review.export(tmp_path, config, visual_output, **flags)
    visual = orjson.loads(visual_output.read_bytes())
    assert visual["spatial_calibration"] == dict(
        profile_sha256=sha256(profile.read_bytes()).hexdigest(),
        method="visual_stabilized_v1",
        points=[dict(player_uid="v", video_ms=160, position=[34.05, 48])],
    )
    assert visual["invalidated_positions"] == invalid
    assert options == [False, True]
    with pytest.raises(FileExistsError):
        review.export(tmp_path, config, output)
    config.write_bytes(config.read_bytes() + b" ")
    with pytest.raises(ValueError):
        review.export(tmp_path, config, tmp_path / "other.json")


def test_prior_review_cannot_be_overwritten_by_a_missing_position_fill():
    _, route, _ = scene()
    old = dict(window(point(80)), rule="occlusion_evidence")
    new = dict(window(point(0), point(80, 30)), rule="weak_observation")
    for order in ([old, new], [new, old]):
        assert review.resolve(route, order) == dict(accepted=[old], conflicts=[new])
    rival = dict(window(point(80, 30)), rule="mirror_path_evidence")
    assert review.resolve(route, [old, rival, new])["accepted"] == []


def test_position_estimates_are_bound_to_the_capture_and_run_after_retractions(
    tmp_path, monkeypatch
):
    raw, route, source = scene(prior=True)
    config = tmp_path / "source.json"
    config.write_bytes(orjson.dumps({"sources": {"m": source}}))
    pins = {}

    def store(name, data):
        content = orjson.dumps(data)
        (tmp_path / name).write_bytes(content)
        pins[name] = sha256(content).hexdigest()

    store("raw.json", raw)
    store("routes.json", route)
    store(
        "receipt.json",
        dict(
            pipeline="v2",
            round_uid="m-r001",
            config_sha256=sha256(config.read_bytes()).hexdigest(),
            media_sha256="media",
            routes_sha256=pins["routes.json"],
        ),
    )
    estimates = [dict(video_ms=t, position=[81, 80]) for t in (0, 80, 160)]
    bundle = dict(
        round_uid="m-r001",
        capture=pins,
        matched_replay_positions_used=False,
        tracks=[dict(window(*estimates), rule="estimate")],
    )
    proposals = tmp_path / "estimates.json"
    output = tmp_path / "review.json"
    for bad in (
        dict(round_uid="m-r002"),
        dict(capture=dict(pins, **{"raw.json": "other"})),
        dict(matched_replay_positions_used=True),
    ):
        proposals.write_bytes(orjson.dumps({**bundle, **bad}))
        with pytest.raises(ValueError, match="capture"):
            review.export(tmp_path, config, output, position_tracks=proposals)
        assert not output.exists()

    monkeypatch.setattr(review, "RULES", ())
    invalid = [dict(player_uid="u", video_ms=80, reason="cross_round_interpolation")]
    monkeypatch.setattr(
        review.cross_round_guard, "inspect_crossings", lambda *a, **kw: invalid
    )
    proposals.write_bytes(orjson.dumps(bundle))
    review.export(tmp_path, config, output, position_tracks=proposals)
    record = orjson.loads(output.read_bytes())
    assert record["capture"] == pins
    assert record["position_tracks_sha256"] == sha256(proposals.read_bytes()).hexdigest()
    assert record["invalidated_positions"] == invalid
    assert record["pointwise"] == {"accepted": 2, "reserved": 1}
    assert [w["points"][0]["video_ms"] for w in record["accepted"]] == [0, 160]
    assert record["conflicts"][0]["conflict_reason"] == "reserved"


def test_reject_team_only_minimap():
    raw, route, source = scene()
    raw["minimap_team_uid"] = "A"
    with pytest.raises(ValueError, match="full observer"):
        review.review(raw, route, source, "m-r001")


def test_accepted_positions_take_precedence_before_comparing_new_rules():
    _, route, _ = scene()
    old = dict(window(point(80)), rule="opening_contacts")
    rejected = window(point(240))
    overlap = window(point(80), point(160))
    independent = window(point(160, 30))
    previous = dict(accepted=[old], conflicts=[rejected])
    for additions in ([overlap, independent], [independent, overlap]):
        assert review.extend_review(route, previous, additions) == dict(
            accepted=[old, independent], conflicts=[rejected, overlap]
        )
    assert previous == dict(accepted=[old], conflicts=[rejected])


def test_new_rules_abstain_on_disagreement():
    _, route, _ = scene()
    tied = [window(point(80)), window(point(80, 30), point(160))]
    assert review.extend_review(route, dict(accepted=[], conflicts=[]), tied) == dict(
        accepted=[], conflicts=tied
    )


def test_surface_review_cannot_displace_a_previously_accepted_window(monkeypatch):
    raw, route, src = scene()
    old = window(point(80))
    overlap = window(point(80, 35), point(160, 40))
    independent = window(point(160))
    order = (
        review.surface_portrait,
        review.opening_bootstrap,
        review.surface_companion,
    )
    monkeypatch.setattr(review, "RULES", order)
    for rule, proposal in zip(order, (overlap, old, independent)):
        monkeypatch.setattr(rule, "proposals", lambda *args, w=proposal: [w])
    result = review.review(raw, route, src, "m-r001")
    assert result["accepted"] == [
        dict(old, rule="opening_bootstrap"),
        dict(independent, rule="surface_companion"),
    ]
    assert result["conflicts"] == [dict(overlap, rule="surface_portrait")]


def test_contact_recovery_reserves_surface_estimates_before_comparing_new_windows(
    monkeypatch,
):
    raw, route, source = scene()
    first = window(point(80))
    blocked = window(point(80, 28), point(160, 30))
    free = window(point(160))
    other = window(point(240, 27))
    conflict = window(point(240, 29))
    rules = (
        review.static_marker,
        review.crowd_edge,
        review.surface_stationary,
        review.crowd_pair,
        review.repeated_portrait,
    )
    monkeypatch.setattr(review, "RULES", rules)
    for rule, w in zip(rules, (blocked, free, first, other, conflict)):
        monkeypatch.setattr(rule, "proposals", lambda *args, w=w: [w])
    result = review.review(raw, route, source, "m-r001")
    assert [w["rule"] for w in result["accepted"]] == [
        "surface_stationary",
        "crowd_edge",
    ]
    assert {w["rule"] for w in result["conflicts"]} == {
        "static_marker",
        "crowd_pair",
        "repeated_portrait",
    }


def test_mobility_preserves_discontinuity_and_reserves_contacts(monkeypatch):
    raw, route, source = scene()
    first = window(point(80))
    blocked = window(point(80, 28), point(160, 30))
    landing = dict(point(160), break_before=True)
    free = window(landing, point(240))
    rules = (review.fast_contact, review.portal_return, review.crowd_pair)
    monkeypatch.setattr(review, "RULES", rules)
    for rule, w in zip(rules, (blocked, free, first)):
        monkeypatch.setattr(rule, "proposals", lambda *args, w=w: [w])
    result = review.review(raw, route, source, "m-r001")
    assert [w["rule"] for w in result["accepted"]] == ["crowd_pair", "portal_return"]
    assert result["accepted"][1]["points"][0] == landing
    assert [w["rule"] for w in result["conflicts"]] == ["fast_contact"]


def test_extended_overlap_reserves_prior_slots_and_keeps_camera_breaks(monkeypatch):
    raw, route, source = scene()
    reserved = window(point(80))
    blocked = window(point(80, 28), point(160))
    start = dict(point(240), break_before=True)
    free = window(start, point(320))
    rules = (review.opening_overlap, review.sustained_overlap, review.fast_contact)
    monkeypatch.setattr(review, "RULES", rules)
    for rule, w in zip(rules, (blocked, free, reserved)):
        monkeypatch.setattr(rule, "proposals", lambda *args, w=w: [w])
    result = review.review(raw, route, source, "m-r001")
    assert [w["rule"] for w in result["accepted"]] == [
        "fast_contact",
        "sustained_overlap",
    ]
    assert result["accepted"][1]["points"][0] == start
    assert [w["rule"] for w in result["conflicts"]] == ["opening_overlap"]


def test_stack_and_portrait_review_respects_previous_windows_and_ties(monkeypatch):
    raw, route, source = scene()
    old = window(point(80))
    blocked = window(point(80, 24), point(160))
    free = window(point(160))
    first = window(point(240, 24))
    second = window(point(240, 25))
    arrival = window(dict(point(320), break_before=True))
    assert (
        review.RULES[-len(review.FOLLOWUP_RULES) - 8 : -len(review.FOLLOWUP_RULES)]
        == review.EXTENDED_RULES
        == (
            review.triple_stack,
            review.anchor_outlier,
            review.drift_prior,
            review.false_portrait,
            review.portrait_prior,
            review.vacated_site,
            review.fifth_portrait,
            review.moving_opening,
        )
    )
    monkeypatch.setattr(
        review, "RULES", (*review.EXTENDED_RULES, review.sustained_overlap)
    )
    for rule, proposals in zip(
        review.RULES,
        ([blocked], [free], [first], [arrival], [second], [], [], [], [old]),
        strict=True,
    ):
        monkeypatch.setattr(rule, "proposals", lambda *args, ws=proposals, **kwargs: ws)
    result = review.review(raw, route, source, "m-r001")
    assert result["accepted"] == [
        dict(old, rule="sustained_overlap"),
        dict(free, rule="anchor_outlier"),
        dict(arrival, rule="false_portrait"),
    ]
    assert {w["rule"] for w in result["conflicts"]} == {
        "triple_stack",
        "drift_prior",
        "portrait_prior",
    }


def test_dependent_rules_see_only_the_completed_earlier_pass(monkeypatch):
    raw, route, source = scene()
    old = window(point(80))
    first = window(point(160))
    observed = []

    def dependent(*args, previous):
        observed.append(previous)
        return []

    monkeypatch.setattr(
        review,
        "RULES",
        (review.fifth_portrait, review.anchor_outlier, review.sustained_overlap),
    )
    monkeypatch.setattr(review.fifth_portrait, "proposals", dependent)
    monkeypatch.setattr(review.anchor_outlier, "proposals", lambda *_: [first])
    monkeypatch.setattr(review.sustained_overlap, "proposals", lambda *_: [old])
    review.review(raw, route, source, "m-r001")
    assert observed == [
        dict(accepted=[dict(old, rule="sustained_overlap")], conflicts=[])
    ]


def test_followup_uses_the_complete_review_even_if_rules_are_reordered(monkeypatch):
    raw, route, source = scene()
    first, second = window(point(80)), window(point(160))
    conflicting, extra = window(point(160, 30)), window(point(240))
    seen = []

    def proposals(*args, previous):
        seen.append(previous["accepted"])
        return [conflicting, extra]

    assert review.companion_prior in review.FOLLOWUP_RULES
    assert review.RULES[-len(review.FOLLOWUP_RULES) :] == review.FOLLOWUP_RULES
    monkeypatch.setattr(
        review,
        "RULES",
        (review.companion_prior, review.moving_opening, review.sustained_overlap),
    )
    monkeypatch.setattr(review.sustained_overlap, "proposals", lambda *_: [first])
    monkeypatch.setattr(
        review.moving_opening, "proposals", lambda *_, previous: [second]
    )
    monkeypatch.setattr(review.companion_prior, "proposals", proposals)
    result = review.review(raw, route, source, "m-r001")
    expected = [
        dict(first, rule="sustained_overlap"),
        dict(second, rule="moving_opening"),
    ]
    assert seen == [expected]
    assert result["accepted"] == [*expected, dict(extra, rule="companion_prior")]
    assert result["conflicts"] == [dict(conflicting, rule="companion_prior")]


def test_coverage_sees_accepted_companion_slots_regardless_of_input_order(monkeypatch):
    raw, route, source = scene()
    first, extra = window(point(80)), window(point(160))
    collision = window(point(80, 40))
    expected = dict(first, rule="companion_prior")
    seen = []

    def proposals(*args, previous):
        seen.append(previous["accepted"])
        return [collision, extra]

    assert review.coverage_contact in review.RULES
    monkeypatch.setattr(
        review, "RULES", (review.coverage_contact, review.companion_prior)
    )
    monkeypatch.setattr(
        review.companion_prior, "proposals", lambda *_, previous: [first]
    )
    monkeypatch.setattr(review.coverage_contact, "proposals", proposals)
    result = review.review(raw, route, source, "m-r001")
    assert seen == [[expected]]
    assert result["accepted"] == [expected, dict(extra, rule="coverage_contact")]
    assert result["conflicts"] == [dict(collision, rule="coverage_contact")]


def test_interior_bridge_receives_both_earlier_adjustments(monkeypatch):
    raw, route, source = scene()
    first, second, third = (window(point(t)) for t in [80, 160, 240])
    assert review.PRE_CARRIER_RULES == (
        review.companion_prior,
        review.coverage_contact,
        review.portrait_bridge,
    )
    monkeypatch.setattr(review, "RULES", tuple(reversed(review.PRE_CARRIER_RULES)))
    for rule, proposal in zip(review.PRE_CARRIER_RULES, [first, second]):
        monkeypatch.setattr(rule, "proposals", lambda *_, previous, w=proposal: [w])

    def bridge(*_, previous):
        assert [p["rule"] for p in previous["accepted"]] == [
            "companion_prior",
            "coverage_contact",
        ]
        return [third]

    monkeypatch.setattr(review.portrait_bridge, "proposals", bridge)
    result = review.review(raw, route, source, "m-r001")
    assert result["accepted"][-1] == dict(third, rule="portrait_bridge")


def test_named_carrier_slots_are_preserved_before_new_evidence(monkeypatch):
    raw, route, source = scene()
    assert review.FOLLOWUP_RULES == (
        *review.PRE_CARRIER_RULES,
        *review.CORROBORATION_RULES,
    )
    rules = (
        review.portrait_bridge,
        review.opening_marker,
        review.mid_match_marker,
        review.group_motion,
        review.relocation_destination,
        review.return_detections,
    )
    assert all(rule in review.RULES for rule in rules)
    monkeypatch.setattr(review, "RULES", tuple(reversed(rules)))
    marker = object()
    seen = []

    def before(*_, previous):
        assert not previous["accepted"]
        return [window(point(0))]

    def named(*_, previous, carrier):
        assert carrier is marker
        assert previous["accepted"][-1]["rule"] == "portrait_bridge"
        return [dict(window(point(80)), rule="carrier_path")]

    def later(*_, previous):
        seen.append([w["rule"] for w in previous["accepted"]])
        return [window(point(80, 40)), window(point(80 + 80 * len(seen)))]

    monkeypatch.setattr(review.portrait_bridge, "proposals", before)
    monkeypatch.setattr(review.carrier_path, "proposals", named)
    monkeypatch.setattr(review.opening_marker, "proposals", later)
    monkeypatch.setattr(review.mid_match_marker, "proposals", later)
    monkeypatch.setattr(review.group_motion, "proposals", later)
    monkeypatch.setattr(review.relocation_destination, "proposals", later)
    monkeypatch.setattr(review.return_detections, "proposals", later)
    record = review.review(raw, route, source, "m-r001", carrier=marker)
    expected = [
        "portrait_bridge",
        "carrier_path",
        "opening_marker",
        "mid_match_marker",
        "group_motion",
        "relocation_destination",
        "return_detections",
    ]
    assert seen == [expected[:i] for i in range(2, len(expected))]
    assert [w["rule"] for w in record["accepted"]] == expected
    assert len(record["conflicts"]) == len(expected) - 2
    assert record["accepted"][1]["points"] == [point(80)]


def test_omitting_a_conflicting_rule_reopens_slots_for_dependent_rules(monkeypatch):
    rules = (review.opening_overlap, review.sustained_overlap, review.fifth_portrait)
    monkeypatch.setattr(review, "RULES", rules)
    monkeypatch.setattr(rules[0], "proposals", lambda *_: [window(point(80, 20))])
    monkeypatch.setattr(rules[1], "proposals", lambda *_: [window(point(80, 30))])

    def dependent(*_, previous):
        return [] if previous["accepted"] else [window(point(160))]

    monkeypatch.setattr(review.fifth_portrait, "proposals", dependent)
    args = scene()
    full = review.review(*args, "m-r001")
    omitted = review.review(*args, "m-r001", omit=["sustained_overlap"])
    assert [w["rule"] for w in full["accepted"]] == ["fifth_portrait"]
    assert len(full["conflicts"]) == 2
    assert [w["rule"] for w in omitted["accepted"]] == ["opening_overlap"]
    assert omitted["conflicts"] == []
    assert review.review(*args, "m-r001") == full


def test_omit_dependent_followup_and_carrier_but_keep_crossing_guard(monkeypatch):
    rules = (review.fifth_portrait, review.coverage_contact)
    monkeypatch.setattr(review, "RULES", rules)
    for rule in (*rules, review.carrier_path):
        monkeypatch.setattr(rule, "proposals", lambda *a, **k: pytest.fail("omitted"))
    monkeypatch.setattr(
        review.cross_round_guard, "inspect_crossings", lambda *a, **k: ["checked"]
    )
    assert set(review.rule_names()) == {
        "fifth_portrait", "coverage_contact", "carrier_path",
    }
    result = review.review(
        *scene(), "m-r001", carrier={"known": True}, guard_round_crossings=True,
        omit=iter(review.rule_names()),
    )
    assert result == dict(accepted=[], conflicts=[], invalidated_positions=["checked"])
    with pytest.raises(ValueError, match="Unknown review rules"):
        review.review(*scene(), "m-r001", omit=["missing"])


def test_export_omissions_are_recorded_before_optional_video_io(tmp_path, monkeypatch):
    monkeypatch.setattr(review, "RULES", (opening_contacts,))
    raw, route, source = scene()
    config = tmp_path / "config.json"
    config.write_bytes(orjson.dumps({"sources": {"m": source}}))
    (tmp_path / "raw.json").write_bytes(orjson.dumps(raw))
    route_bytes = orjson.dumps(route)
    (tmp_path / "routes.json").write_bytes(route_bytes)
    receipt = dict(
        pipeline="v2",
        round_uid="m-r001",
        config_sha256=sha256(config.read_bytes()).hexdigest(),
        media_sha256="media",
        routes_sha256=sha256(route_bytes).hexdigest(),
    )
    (tmp_path / "receipt.json").write_bytes(orjson.dumps(receipt))
    path = tmp_path / "reduced.json"
    review.export(
        tmp_path, config, path, carrier_video=tmp_path / "absent.mp4",
        omit=["opening_contacts", "carrier_path", "opening_contacts"],
    )
    data = orjson.loads(path.read_bytes())
    assert data["omitted_review_rules"] == ["carrier_path", "opening_contacts"]
    assert not data["accepted"] and "carrier_evidence" not in data


def test_reuse_only_pinned_carrier_measurements_from_the_same_capture(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(review, "RULES", ())
    raw, route, source = scene()
    config = tmp_path / "config.json"
    config.write_bytes(orjson.dumps({"sources": {"m": source}}))
    (tmp_path / "raw.json").write_bytes(orjson.dumps(raw))
    routes = orjson.dumps(route)
    (tmp_path / "routes.json").write_bytes(routes)
    receipt = dict(
        pipeline="v2",
        round_uid="m-r001",
        config_sha256=sha256(config.read_bytes()).hexdigest(),
        media_sha256="media",
        routes_sha256=sha256(routes).hexdigest(),
    )
    (tmp_path / "receipt.json").write_bytes(orjson.dumps(receipt))
    first, second = tmp_path / "first.json", tmp_path / "second.json"
    evidence = review.carrier_marker.CarrierEvidence(
        "m-r001", "media", (0, 0, 30, 30), ((80, "u", [20, 40]),)
    )
    monkeypatch.setattr(review.carrier_marker, "capture", lambda *_: evidence)

    def proposals(*_, carrier, previous):
        assert carrier == evidence and not previous["accepted"]
        return [window(point(80))]

    monkeypatch.setattr(review.carrier_path, "proposals", proposals)
    pin = review.export(tmp_path, config, first, carrier_video=tmp_path / "clip")["sha256"]
    monkeypatch.setattr(review.carrier_marker, "capture", lambda *_: pytest.fail("decoded"))
    args = dict(carrier_review=first, carrier_review_sha256=pin)
    review.export(tmp_path, config, second, **args)
    assert orjson.loads(second.read_bytes()) == dict(
        orjson.loads(first.read_bytes()), carrier_review_sha256=pin
    )
    new = tmp_path / "mismatch.json"
    with pytest.raises(ValueError, match="together"):
        review.export(tmp_path, config, new, carrier_review=first)
    with pytest.raises(ValueError, match="one source"):
        review.export(tmp_path, config, new, carrier_video=tmp_path / "clip", **args)
    with pytest.raises(ValueError, match="digest mismatch"):
        review.export(
            tmp_path, config, new, carrier_review=first, carrier_review_sha256="0" * 64
        )
    (tmp_path / "raw.json").write_bytes(orjson.dumps(dict(raw, different=True)))
    with pytest.raises(ValueError, match="same V2 capture"):
        review.export(tmp_path, config, new, **args)
    assert not new.exists()
