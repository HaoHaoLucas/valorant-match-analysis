import pytest

from src.vod_enrichment.trajectory_v2 import recover
from src.vod_enrichment.trajectory_v2_evidence import unsupported_times
from src.vod_enrichment.trajectory_video_recovery import constrain_life
from test_trajectory_v2 import clip


def test_model_manifest_precedence(tmp_path, monkeypatch):
    from src.vod_enrichment import trajectory_route_export as export

    installed = tmp_path / 'release' / 'models.json'
    monkeypatch.setattr(export, 'INSTALLED_MODELS', installed)
    config = tmp_path / 'maps' / 'input.json'
    with pytest.raises(ValueError, match='--models'):
        export.resolve_v2_models(None, config, {})
    installed.parent.mkdir()
    installed.write_text('{}')
    assert export.resolve_v2_models(None, config, {}) == installed
    source = {'models': 'pinned.json'}
    assert export.resolve_v2_models(None, config, source) == config.parent / 'pinned.json'
    explicit = tmp_path / 'experiment.json'
    assert export.resolve_v2_models(explicit, config, source) == explicit


def test_flash_bridges_visible_positions_and_preserves_real_cuts():
    raw = clip([[(10, {"a": 1})], [], [], [], [(12, {"a": 1})]])
    raw["frames"][2]["view_valid"] = False
    out = recover(raw, bridge_dropouts=True)["frames"]
    assert [f["players"][0]["position"] for f in out] == [
        [10, 20],
        [10.5, 20],
        None,
        [11.5, 20],
        [12, 20],
    ]
    assert out[1]["players"][0]["identity_status"] == "ambiguous"
    for kind in ("pause", "missing", "replay"):
        raw["frames"][2]["validity"] = {"clock_span_kind": kind}
        blocked = recover(raw, bridge_dropouts=True)["frames"]
        assert [blocked[i]["players"][0]["position"] for i in (1, 2, 3)] == [[10, 20], None, [12, 20]]
    raw["frames"][2]["validity"] = {"cut": True}
    assert recover(raw, bridge_dropouts=True)["frames"][1]["players"][0][
        "position"
    ] == [10, 20]


def test_relocation_is_player_and_round_specific():
    raw = clip([[(10, {"a": 1}), (80, {"b": 1})], [], [(90, {"a": 1}), (80, {"b": 1})]])
    raw["asset_id"] = "vod"
    event = dict(
        verified=True,
        player_uid="a",
        evidence_id="hud+pixels",
        asset_id="vod",
        round_uid="r1",
        video_ms=200,
    )
    raw["visual_relocations"] = [event]
    fs = recover(raw)["frames"]
    assert (
        fs[2]["players"][0]["position"] == [90, 20]
        and fs[2]["players"][0]["break_before"]
    )
    assert not fs[2]["players"][1]["break_before"]
    event["round_uid"] = "r2"
    with pytest.raises(ValueError):
        recover(raw)


def test_revisit_uses_only_visible_long_windows():
    raw = clip([[] for _ in range(30)])
    raw["frames"][14]["view_valid"] = False
    routes = recover(raw)
    times = unsupported_times(routes, raw["observations"])
    assert 1400 not in times and 0 in times and 1500 in times
    raw["frames"] = raw["frames"][:10]
    raw["observations"] = raw["observations"][:10]
    assert not unsupported_times(recover(raw), raw["observations"])


def test_revisit_excludes_conflicted_player_without_hiding_other_slots():
    raw = clip([[] for _ in range(21)])
    routes = recover(raw)
    routes["frames"][10]["players"][0].update(identity_conflict=True)
    targets = unsupported_times(routes, raw["observations"])
    assert targets[1000] == {"b"}
    assert all("a" not in uids for uids in targets.values())


def test_death_persists_after_banner_until_sustained_fresh_living_hud():
    raw = clip([[] for _ in range(32)])
    raw["asset_id"] = "vod"
    raw["roster"] = [
        dict(player_uid="a", team_uid="one", agent="clove"),
        dict(player_uid="b", team_uid="two", agent="sova"),
    ]
    ev = dict(
        asset_id="vod",
        round_uid="r1",
        events=[dict(player_uid=p, video_ms=100, last_seen_ms=500) for p in ("a", "b")],
    )
    for frame in raw["frames"][13:]:
        t = frame["video_ms"]
        frame["players"][0].update(life_state="alive", life_observed_at_ms=t if t >= 2000 else 0)
    constrain_life(raw, ev)
    for frame in raw["frames"][1:20]:
        assert all(p["life_state"] == "dead" and p["position"] is None for p in frame["players"])
    returned, other = raw["frames"][20]["players"]
    assert returned["life_state"] == "alive" and returned["break_before"]
    assert other["life_state"] == "dead"


def test_clove_return_requires_fresh_living_readings():
    from src.vod_enrichment.trajectory_video_recovery import clove_returns

    raw = clip([[] for _ in range(24)])
    raw["asset_id"] = "vod"
    raw["roster"][0]["agent"] = "clove"
    raw["roster"][1]["agent"] = "sage"
    for f in raw["frames"]:
        p = f["players"][0]
        p.update(life_state="alive", life_observed_at_ms=0)
        if f["video_ms"] in (1200, 1400, 1600, 1800):
            p["life_observed_at_ms"] = f["video_ms"]
    feed = dict(events=[dict(player_uid="a", video_ms=0)])
    assert clove_returns(raw, feed)[0]["video_ms"] == 1200
    raw["frames"][14]["view_valid"] = False
    assert clove_returns(raw, feed) == []


def test_only_last_living_portrait_adds_exact_death_observation():
    from src.vod_enrichment.trajectory_v2_evidence import death_observations

    raw = clip([[], [], []])
    raw["observations"].pop(1)
    raw["frames"][2]["players"][0]["life_state"] = "dead"
    event = dict(
        player_uid="a",
        round_uid="r1",
        location_source="observed_portrait_transition",
        transition=dict(
            before_ms=100,
            after_ms=200,
            center_px=[40, 30],
            position=[10, 12],
            glyph_witness_ms=[200],
        ),
    )
    assert death_observations(raw, [event], 18) == 1
    out = recover(raw)
    assert out["frames"][1]["players"][0]["method"] == "casualty_evidence"
    assert out["frames"][2]["players"][0]["position"] is None
    event["transition"]["before_ms"] = 200
    assert death_observations(raw, [event], 18) == 0


def test_solved_terminal_identity_supplies_last_seen_instead_of_raw_assignment():
    from src.vod_enrichment import trajectory_route_deaths as deaths

    raw = clip([[(10, {"a": 1})] for _ in range(9)] + [
        [(11, {"a": 1}), (85, {"a": 1})], [], [], [],
    ])
    raw["asset_id"] = "vod"
    for p in raw["roster"]:
        p["team_uid"] = p["player_uid"]
    victim = raw["frames"][9]["players"][0]
    victim.update(position=[85, 20], position_source="observed", identity_status="assigned")
    feed = dict(asset_id="vod", round_uid="r1", events=[
        dict(player_uid="a", video_ms=1000, last_seen_ms=1200),
    ])
    constrain_life(raw, feed)

    (raw_event,) = deaths.measure(raw, {}, feed)
    (solved_event,) = deaths.measure(recover(raw), {}, feed)
    assert raw_event["position"] == [85, 20]
    assert solved_event["location_source"] == "last_seen_estimate"
    assert solved_event["position"] == [10, 20]


def test_unknown_segment_keeps_speed_constraints_and_real_life_boundaries():
    from src.vod_enrichment.trajectory_v2 import prepare

    raw = clip([[] for _ in range(10)])
    segments = [None, "s0", None, "s0", None, "s1", None, None, "s1", None]
    for i, (frame, segment) in enumerate(zip(raw["frames"], segments)):
        frame["players"][0].update(
            life_state="dead" if i == 6 else "alive" if segment else "unknown",
            life_segment_id=segment,
        )
    raw["frames"][8]["validity"] = {"cut": True}
    assert prepare(raw)[3]["a"] == [0, 0, 0, 0, 0, 5, None, 7, None, 9]


@pytest.mark.parametrize("mode", ["legacy", "weighted_sum"])
def test_team_arc_rejects_opponent_and_stays_anonymous(mode):
    raw = clip([[(10, {"a": 1})], [(10, {})], [(10, {"a": 1})]])
    for p in raw["roster"]:
        p["team_uid"] = p["player_uid"]
    det = raw["observations"][1]["detections"][0]
    det["native_arc_evidence"] = {"color": "red", "team_uid": "b"}
    middle = recover(raw, scoring=mode)["frames"][1]["players"]
    assert all(det["detection_id"] not in p["observation_ids"] for p in middle)
    det["native_arc_evidence"]["team_uid"] = "a"
    own = recover(raw, scoring=mode)["frames"][1]["players"][0]
    assert own["observation_ids"] == [det["detection_id"]]
    assert (own["position_source"], own["identity_status"]) == ("tracked", "ambiguous")


def test_supplied_hud_preserves_witness_freshness(monkeypatch, tmp_path):
    import numpy as np
    from src.vod_enrichment import trajectory_video_recovery as video

    roster = [
        dict(player_uid=str(i), agent="clove" if i == 0 else "sage") for i in range(10)
    ]
    times = [1000, 1200, 1400, 1600]
    rid = "map-r001"
    source = dict(
        media_path="video",
        map_id="map",
        intervals={"1": [1000, 1600]},
        roster=roster,
        registration={"rect": [0, 0, 16, 16]},
    )
    hud = dict(
        mode="video_only",
        map_uid="map",
        roster=roster,
        provenance={"media_sha256": "sha"},
        frames=[
            dict(
                video_ms=t,
                round_uid=rid,
                view_valid=True,
                players=[
                    dict(
                        player_uid=p["player_uid"],
                        life_state="alive",
                        life_segment_id=None,
                    )
                    for p in roster
                ],
            )
            for t in times
        ],
    )
    monkeypatch.setattr(video, "map_image", lambda _: tmp_path / "map.png")
    monkeypatch.setattr(video.smoke_layout, "template", lambda *args: None)
    monkeypatch.setattr(
        video.smoke_layout, "check", lambda *args: {"coordinate_transform_valid": True}
    )
    monkeypatch.setattr(
        video.media,
        "frames",
        lambda *a, **kw: [(t, np.zeros((16, 16, 3), np.uint8)) for t in times],
    )

    class Reader:
        def __init__(self, *args):
            self.life = {}

        def observe(self, rid, t, image, visible, *, broadcast_replay=False):
            if t == 1200:
                self.life["0"] = dict(life_state="alive", life_observed_at_ms=t)

        def mapping(self):
            return {}

    monkeypatch.setattr(video, "RoundHUD", Reader)
    for f in hud["frames"]:
        f["players"][0]["life_observed_at_ms"] = f["video_ms"]
    feed = {"events": [dict(video_ms=0, player_uid="0")]}

    def timeline():
        return video.timeline(source, 1, "sha", hud)

    assert video.clove_returns(timeline(), feed)[0]["hud_witness_ms"] == times
    for f in hud["frames"]:
        f["players"][0].pop("life_observed_at_ms")
    states = timeline()
    assert [f["players"][0].get("life_observed_at_ms") for f in states["frames"]] == [
        None,
        1200,
        None,
        None,
    ]
    assert video.clove_returns(states, feed) == []
    hud["frames"][1]["players"][0]["life_state"] = "dead"
    assert timeline()["frames"][1]["players"][0].get("life_observed_at_ms") is None


def test_requested_deaths_reports_unavailable_ocr_before_publication(
    monkeypatch, tmp_path
):
    from src.vod_enrichment import trajectory_video_recovery as video

    bundle = dict(frames=[dict(round_uid="r")], hud_mapping=dict(round_uid="r"))
    monkeypatch.setattr(
        video, "read", lambda _: {"sources": {"map": {"map_id": "map"}}}
    )
    monkeypatch.setattr(video, "media_sha256", lambda *_: "sha")
    monkeypatch.setattr(video, "timeline", lambda *args: bundle)
    monkeypatch.setattr(
        video.killfeed, "scan", lambda *args, **kwargs: dict(status="ocr_unavailable", events=[])
    )
    with pytest.raises(RuntimeError, match="--deaths.*ocr_unavailable"):
        video.run("video", "config", "map", 1, "models", tmp_path / "out", deaths=True)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "status,scope,expected,count",
    [("resolved", None, "a", 1), ("conflicting_named_hud", None, None, 1),
     ("resolved", "a", "a", 1), ("resolved", "b", None, 0), ("conflicting_named_hud", "a", None, 0)],
)
def test_arc_mapping_uses_timestamp_scoped_round_report(monkeypatch, status, scope, expected, count):
    from src.vod_enrichment import trajectory_v2_evidence as evidence

    raw = clip([[]])
    for p in raw["roster"]:
        p["team_uid"] = p["player_uid"]
    raw["minimap_team_uid"] = scope
    routes = recover(raw)
    player = routes["frames"][0]["players"][0]
    player.update(position=[10, 20], uncertainty={"radius_percent": 4})
    obs = raw["observations"][0]
    obs["detections"].append(
        dict(detection_id="origin", center_px=[10, 20], center_plot=[10, 20])
    )
    monkeypatch.setattr(evidence, "unsupported_times", lambda *_: {0: {"a"}})
    monkeypatch.setattr(evidence.appearance, "_crops_at", lambda *_: [(0, None)])
    monkeypatch.setattr(
        evidence.arcs,
        "propose",
        lambda roi, centers, color, origins, diameter: (
            [dict(color=color, score=1, center_px=[20, 20])] if color == "red" else []
        ),
    )
    source = dict(
        avatar_diameter_px=10,
        media_path="video",
        registration={
            "rect": [0, 0, 100, 100],
            "homography": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        },
    )
    mapping = dict(
        round_uid="r1",
        intervals=[
            dict(
                start_ms=0,
                end_ms=0,
                status=status,
                mapping={"teal": {"team_uid": "b"}, "red": {"team_uid": "a"}},
            )
        ],
    )
    assert (
        evidence.supplement(
            raw, routes, source, None, overlap_arcs=True, mapping=mapping
        )["arcs_added"]
        == count
    )
    if not count:
        assert len(obs["detections"]) == 1
        return
    det = obs["detections"][-1]
    if scope:
        from src.vod_enrichment.trajectory_v2 import minimap_detection_filter, minimap_players
        assert minimap_detection_filter(raw, minimap_players(raw))(det)
    assert det["identity_scores"] == {}
    assert det["native_arc_evidence"].get("team_uid") == expected


def test_sustained_explicit_hud_death_persists_through_unknown():
    raw = clip([[] for _ in range(14)])
    for f in raw["frames"][:8]:
        f["players"][0]["life_state"] = "dead"
    constrain_life(raw, {"events": []})
    p = raw["frames"][-1]["players"][0]
    assert p["life_source"] == "sustained_named_hud_death"
    assert p["life_state"] == "dead" and p["position"] is None


@pytest.mark.parametrize("variant", ["return", "gray_only", "missing_gray", "stale", "replay", "pause", "missing", "map_dropout", "cut", "duplicate_banner"])
def test_sage_return_reopens_only_after_fresh_named_card_transition(variant):
    from src.vod_enrichment.trajectory_video_recovery import sage_returns

    raw = clip([[] for _ in range(65)])
    raw["asset_id"] = "vod"
    raw["roster"] = [dict(player_uid=u, team_uid="one", agent="sage") for u in ("a", "b")]
    readings = {t: "living_bar" for t in range(0, 1000, 200)}
    readings.update({t: "gray_portrait" for t in range(1200, 3600, 200)})
    if variant == "missing_gray":
        readings = dict.fromkeys(readings, "living_bar")
    if variant != "gray_only":
        readings.update({t: "living_bar" for t in range(3600, 5400, 1000 if variant == "stale" else 200)})
    if variant in ("pause", "missing"):
        raw["frames"][35]["validity"] = dict(clock_span_kind=variant, registration_valid=False)
    if variant == "replay":
        raw["frames"][35].setdefault("validity", {})["broadcast_replay"] = True
    if variant in ("map_dropout", "cut", "duplicate_banner"):
        f = raw["frames"][39]
        f["view_valid"] = False
        f["validity"] = dict(registration_valid=False, cut=variant == "cut")
    raw["return_cards"] = {"a": readings}
    feed = dict(asset_id="vod", round_uid="r1", events=[
        dict(player_uid="a", video_ms=t, last_seen_ms=t+200) for t in (1000, 5600)])
    if variant == "duplicate_banner":
        # The second repeat is within 1800 ms only of the first repeat's last sighting.
        # The genuine kill at 5600 is exactly 1800 ms after the banner disappears.
        feed["events"].extend(dict(player_uid="a", video_ms=t, last_seen_ms=end)
                              for t, end in [(3700, 3800), (2100, 2200)])
    events = sage_returns(raw, feed)
    constrain_life(raw, feed)
    states = [f["players"][0] for f in raw["frames"]]
    assert states[12]["life_state"] == states[-1]["life_state"] == "dead"
    if variant in ("return", "map_dropout", "duplicate_banner"):
        assert len(events) == 1 and events[0]["video_ms"] == 3600
        assert events[0]["killfeed_ms"] == states[36]["verified_return_from_kill_ms"] == 1000
        assert states[36]["life_state"] == "alive"
        assert states[36]["break_before"] and states[40]["life_state"] == "alive"
        assert states[40]["life_segment_id"] == events[0]["evidence_id"]
    else:
        assert not events and states[40]["life_state"] == "dead"


def test_compact_hp_recognizes_low_chroma_portrait_with_digits_and_a_thin_bar():
    import numpy as np
    from src.vod_enrichment.trajectory_video_hud import named_return_card

    frame = np.zeros((180, 480, 3), dtype=np.uint8)
    tpl = {"rect": [100, 40, 100, 24]}
    frame[40:64, 28:76] = (200, 80, 40)
    frame[69:77, 125:140] = 235
    frame[74:80, 160:280] = (180, 230, 20)
    assert named_return_card(frame, tpl, "left") == "living_bar"
    assert named_return_card(frame[:, ::-1], {"rect": [280, 40, 100, 24]}, "right") == "living_bar"
    frame[40:64, 28:76] = 70
    assert named_return_card(frame, tpl, "left") == "living_bar"
    frame[40:64, 28:76] = (200, 80, 40)
    frame[69:77, 125:140] = 0
    assert named_return_card(frame, tpl, "left") is None
    frame[64:88, 160:280] = (180, 230, 20)
    assert named_return_card(frame, tpl, "left") is None
    frame[40:64, 28:76] = 70
    assert named_return_card(frame, tpl, "left") == "gray_portrait"



def test_one_team_minimap_keeps_life_and_rejects_unoriented_mirror_and_opponent():
    raw = clip([
        [(10, {"a": 1, "b": 1})],
        [(11, {"a": 1, "b": 1})],
        [(12, {"a": 1, "b": 1})],
        [(13, {"a": 1, "b": 1})],
    ])
    for player, team in zip(raw["roster"], ("friendly", "opponent"), strict=True):
        player.update(team_uid=team, agent="Hush" if team == "friendly" else "遐思")
    raw["minimap_team_uid"] = "friendly"
    raw["observations"][1]["detections"][0]["visual_team_uid"] = "opponent"
    raw["observations"][2]["detections"][0]["visual_team_uid"] = "friendly"
    raw["observations"][3]["detections"][0]["visual_team_uid"] = "friendly"
    raw["frames"][3]["players"][1].update(life_state="dead", life_source="hud", life_observed_at_ms=300)
    raw["asset_id"] = "vod"
    raw["visual_relocations"] = [dict(
        verified=True, kind="life_return", player_uid="b", evidence_id="return-b",
        asset_id="vod", round_uid="r1", video_ms=200,
    )]
    routes = recover(raw)
    assert routes["minimap_team_uid"] == "friendly"
    assert all(f["players"][0]["position_source"] != "observed" for f in routes["frames"][:2])
    assert routes["frames"][2]["players"][0]["position"] == [12, 20]
    assert all(f["players"][1]["position"] is None for f in routes["frames"])
    assert routes["frames"][3]["players"][1]["life_state"] == "dead"
    assert routes["frames"][3]["players"][1]["life_source"] == "hud"
    assert routes["frames"][3]["players"][1]["life_observed_at_ms"] == 300
    assert routes["frames"][2]["players"][1]["verified_life_return"] == "return-b"
    assert "verified_displacement" not in routes["frames"][2]["players"][1]
    raw["minimap_team_uid"] = "missing"
    with pytest.raises(ValueError, match="round roster"):
        recover(raw)



def test_scoped_raw_state_withholds_opponent_and_rejected_observation():
    from src.vod_enrichment.trajectory_v2 import withhold_outside_minimap

    players = [
        dict(player_uid="a", position=[3, 4], observation_ids=["wrong"], life_state="alive"),
        dict(player_uid="b", position=[20, 30], position_candidates=[dict(position=[20, 30])],
             life_state="unknown", life_observed_at_ms=1250),
        dict(player_uid="c", position=[1, 4], observation_ids=["right"], life_state="alive"),
    ]
    withhold_outside_minimap([{"players": players}], {"a", "c"}, {"wrong"})
    assert [p["position"] for p in players] == [None, None, [1, 4]]
    assert players[1]["life_observed_at_ms"] == 1250
    assert "position_candidates" not in players[1]


def test_scoped_casualty_has_life_timestamp_without_location(monkeypatch):
    from src.vod_enrichment import trajectory_route_deaths as deaths

    routes = {"roster": [dict(player_uid="a", team_uid="visible"),
                         dict(player_uid="b", team_uid="hidden")],
              "minimap_team_uid": "visible"}
    casualty = dict(player_uid="b", video_ms=500, position=None, location_source="unknown",
                    marker=None, last_seen=dict(position=[1, 2]))
    monkeypatch.setattr(deaths, "_episodes", lambda *_: [casualty])
    assert deaths.measure(routes, {}, {}) == [dict(
        player_uid="b", video_ms=500, position=None, location_source="unknown",
        marker=None, last_seen=None, position_basis="unknown",
    )]



def test_uncolored_spot_requires_independent_friendly_portrait_in_scoped_minimap():
    raw = clip([[(10, {"a": 1})], [(40, {"a": 0.22})], [(12, {"a": 1})]])
    raw["roster"][0].update(team_uid="visible", agent="omen")
    raw["roster"][1].update(team_uid="hidden", agent="sage")
    raw["minimap_team_uid"] = "visible"
    frames = recover(raw)["frames"]
    assert frames[0]["players"][0]["position"] == [10, 20]
    assert frames[2]["players"][0]["position"] == [12, 20]
    center = frames[1]["players"][0]
    assert center["position"] != [40, 20]
    assert center["position_source"] != "observed"
