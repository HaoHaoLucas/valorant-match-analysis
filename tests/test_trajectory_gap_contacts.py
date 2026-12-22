"""Gap contacts use native support without assigning a hidden player to a peer."""

from copy import deepcopy

import pytest

from src.vod_enrichment.trajectory_gap_contacts import repair
from test_trajectory_sustained import Floor


def _scene(kind):
    jump = kind in ("bracket", "outage")
    roster = [
        dict(player_uid=u, team_uid="A", agent="omen" if jump and u == "u" else u)
        for u in ("u", "v", "w")
    ]
    meta = dict(
        map_uid="m", asset_id="v", coordinate_space="plot_percent", roster=roster
    )
    frames, obs = [], []
    for i in range(80):
        boxes = []
        players = []

        def add(oid, xy, u, score=0.96):
            boxes.append(
                dict(
                    detection_id=oid,
                    center_plot=list(xy),
                    visual_team_uid="A",
                    visual_identity_scores={u: score},
                    detector_score=0.95,
                )
            )

        peer = [35 + max(0, 60 - i) * 0.18, 30 + min(2.5, max(0, i - 58) * 0.2)]
        if kind == "region":
            peer = [35, 30]
        for uid, xy in (
            ("u", [20 if jump and i < 12 else 35, 30]),
            ("v", peer),
            ("w", [60, 65]),
        ):
            oid = f"{uid}-{i}"
            p = dict(
                player_uid=uid,
                life_state="alive",
                life_segment_id=1,
                position_source="observed",
                position=xy,
                observation_ids=[oid],
                identity_status="assigned",
                method="v2_track_assignment",
            )
            players.append(p)
            if uid == "u" and jump and 12 <= i < 23:
                add(oid, xy, uid)
                prior = kind == "outage"
                p.update(
                    position=[20 if prior else 20 + 1.25 * (i - 11), 30],
                    method="v2_last_or_next_location" if prior else "v2_bracket",
                    observation_ids=[],
                    identity_status="ambiguous",
                    position_source="prior_only" if prior else "interpolated",
                    support_ids=["u-11"] if prior else ["u-11", "u-23"],
                )
            elif uid == "u" and kind in ("continued", "separation") and 10 <= i < 70:
                p.update(
                    method="v2_last_or_next_location",
                    observation_ids=[],
                    identity_status="ambiguous",
                    position_source="prior_only",
                    break_before=i == 10,
                    support_ids=["u-70"],
                )
                if kind == "separation" and i >= 60:
                    add(oid, xy, uid, score=0.04)
            elif uid == "u" and kind == "continued" and i == 9:
                p.update(
                    method="hidden_teammate_estimate",
                    position=peer,
                    observation_ids=[],
                    support_ids=["v-9"],
                    rejected_prior_id="u-70",
                    identity_candidates=["u", "v"],
                    identity_status="ambiguous",
                    position_source="extrapolated",
                )
            elif uid == "u" and kind == "region" and 39 <= i <= 41:
                p.update(observation_ids=[], break_before=True)
                if i == 40:
                    p.update(
                        method="unsupported_identity_prior",
                        position=None,
                        position_source=None,
                        identity_status="unassigned",
                        position_region=dict(
                            player_uid="u",
                            video_ms=2000,
                            method="named_hud_and_minimap_spike",
                            hud_badge_score=0.8,
                            radius_percent=4,
                            center=[35, 31],
                            evidence_ids=["hud", "spike"],
                        ),
                    )
                else:
                    p.update(
                        method="hidden_teammate_estimate",
                        position_source="extrapolated",
                        identity_status="ambiguous",
                        identity_candidates=["u", "v"],
                        support_ids=["v-39", "v-40", "v-41"],
                    )
            else:
                add(oid, xy, uid)
        valid = (kind, i) not in (("outage", 23), ("separation", 9))
        if not valid:
            boxes.clear()
            for p in players:
                p.update(
                    position=None,
                    observation_ids=[],
                    method=None,
                    position_source=None,
                    identity_status="unassigned",
                )
        frames.append(
            dict(video_ms=i * 50, round_uid="m-r001", players=players, view_valid=valid)
        )
        obs.append(dict(video_ms=i * 50, detections=boxes, view_valid=valid))
    native = deepcopy(frames)
    for frame in native:
        for p in frame["players"]:
            p.pop("break_before", None)
    raw = dict(
        **meta,
        frames=native,
        observations=obs,
        avatar_diameter_px=18,
        provenance=dict(media_sha256="h"),
    )
    routes = dict(**meta, frames=frames, provenance=dict(upstream=raw["provenance"]))
    src = dict(
        map_id="m",
        media_sha256="h",
        avatar_diameter_px=18,
        roster=roster,
        registration=dict(rect=[0, 0, 400, 400]),
    )
    if kind == "region":
        raw["spike_carrier_samples"] = {
            "2000": deepcopy(frames[40]["players"][0]["position_region"])
        }
    return raw, routes, src


@pytest.mark.parametrize(
    "kind,start,end",
    [
        ("bracket", 13, 23),
        ("outage", 13, 23),
        ("continued", 10, 70),
        ("separation", 10, 70),
        ("region", 40, 41),
    ],
)
def test_recovers_only_the_supported_interval(kind, start, end):
    raw, d, src = _scene(kind)
    original, before = deepcopy((raw, d))
    result = repair(raw, d, src, surface=Floor())
    assert result["applied_cells"] == end - start
    assert original == raw
    for i, (a, b) in enumerate(zip(before["frames"], d["frames"], strict=True)):
        if not start <= i < end:
            assert a == b
            continue
        assert a["players"][1:] == b["players"][1:]
        p = b["players"][0]
        assert p["identity_status"] == "ambiguous" and p["life_state"] == "alive"
        assert p["support_ids"] and not p["observation_ids"]
        assert p.get("break_before", False) == (i == start)
        assert not p.get("verified_displacement")
    first = d["frames"][start]["players"][0]
    if kind in ("bracket", "outage"):
        assert first["position"] == [35, 30]
        assert {"u-12", "u-13"} <= set(first["support_ids"])
    elif kind == "region":
        assert (
            first["position_region"]
            == before["frames"][40]["players"][0]["position_region"]
        )
        assert {"hud", "spike", "v-40"} <= set(first["support_ids"])
    else:
        assert first["position"][0] > 43
    assert not repair(raw, d, src, surface=Floor())["applied_cells"]


def _unchanged(raw, d, src):
    before = deepcopy(d)
    assert not repair(raw, d, src, surface=Floor())["applied_cells"]
    assert before == d


@pytest.mark.parametrize(
    "kind", ["bracket", "outage", "continued", "separation", "region"]
)
@pytest.mark.parametrize(
    "issue",
    ["cut", "life", "dead", "raw", "human", "displacement", "view", "team_scope"],
)
def test_protected_states_veto_the_whole_plan(kind, issue):
    raw, d, src = _scene(kind)
    i = 17 if kind in ("bracket", "outage") else 40
    f = d["frames"][i]
    p = f["players"][0]
    if issue == "cut":
        f["cut"] = True
    if issue == "life":
        p["life_segment_id"] = 2
    if issue == "dead":
        p["life_state"] = "dead"
    if issue == "raw":
        raw["frames"][i]["players"][0]["break_before"] = True
    if issue == "human":
        p["provenance"] = dict(human_confirmed=True)
    if issue == "displacement":
        p["verified_displacement"] = True
    if issue == "view":
        raw["observations"][i]["view_valid"] = False
    if issue == "team_scope":
        src["minimap_team_uid"] = "A"
    _unchanged(raw, d, src)


@pytest.mark.parametrize("kind", ["bracket", "outage"])
@pytest.mark.parametrize(
    "issue",
    [
        "old_site",
        "colour",
        "competitor",
        "drift",
        "owned",
        "borrowed",
        "early_gap",
        "other_agent",
        "bad_root",
        "named",
        "wrong_support",
    ],
)
def test_jump_rejects_weak_or_contested_evidence(kind, issue):
    raw, d, src = _scene(kind)
    obs = raw["observations"]
    box = obs[15]["detections"][0]
    if issue == "old_site":
        obs[16]["detections"].append(
            dict(
                box,
                detection_id="other",
                center_plot=[20, 30],
                visual_identity_scores={},
            )
        )
    if issue == "colour":
        for f in obs[12:23]:
            f["detections"][0]["visual_team_uid"] = None
    if issue == "competitor":
        box["visual_identity_scores"]["w"] = 0.5
    if issue == "drift":
        box["center_plot"] = [42, 30]
    if issue == "owned":
        d["frames"][15]["players"][2]["observation_ids"] = ["u-15"]
    if issue == "borrowed":
        d["frames"][4]["players"][2]["identity_support_ids"] = ["u-15"]
    if issue == "early_gap":
        obs[12]["detections"].pop(0)
    if issue == "other_agent":
        src["roster"][0]["agent"] = "yoru"
    if issue == "bad_root":
        for f in obs[:11]:
            f["detections"][0]["visual_identity_scores"]["u"] = 0.2
    if issue == "named":
        box["named_pov_evidence"] = {"player_uid": "w"}
    if issue == "wrong_support":
        d["frames"][16]["players"][0]["support_ids"] = ["v-11"]
    _unchanged(raw, d, src)


@pytest.mark.parametrize(
    "issue",
    [
        "no_return",
        "no_split",
        "new_life",
        "two_peers",
        "wrong_peer",
        "retired",
        "future_cut",
    ],
)
def test_separation_needs_one_confirmed_contact(issue):
    raw, d, src = _scene("separation")
    obs = raw["observations"]
    if issue == "no_return":
        for f in obs[71:]:
            f["detections"][0]["visual_identity_scores"]["u"] = 0.1
    if issue == "no_split":
        for f in obs[60:70]:
            f["detections"].pop(0)
    if issue == "new_life":
        d["frames"][72]["players"][0]["life_segment_id"] = 3
    if issue == "two_peers":
        for f, frame in zip(obs[50:70], d["frames"][50:70], strict=True):
            a, b = f["detections"][-2:]
            b["center_plot"] = list(a["center_plot"])
            frame["players"][2]["position"] = list(a["center_plot"])
    if issue == "wrong_peer":
        d["frames"][23]["players"][1]["break_before"] = True
    if issue == "retired":
        d["frames"][5]["players"][2]["rejected_observation_ids"] = ["u-69"]
    if issue == "future_cut":
        d["frames"][71]["cut"] = True
    _unchanged(raw, d, src)


@pytest.mark.parametrize("issue", ["prior", "ids", "peer", "human", "across", "jump"])
def test_companion_must_be_the_previous_supported_peer(issue):
    raw, d, src = _scene("continued")
    old = d["frames"][9]["players"][0]
    if issue == "prior":
        old["rejected_prior_id"] = "u-71"
    if issue == "ids":
        old["support_ids"] = ["v-8"]
    if issue == "peer":
        old["identity_candidates"].append("w")
    if issue == "human":
        old["provenance"] = dict(human_confirmed=True)
    if issue == "across":
        old["life_segment_id"] = 8
    if issue == "jump":
        d["frames"][34]["players"][1]["verified_displacement"] = True
    _unchanged(raw, d, src)


@pytest.mark.parametrize(
    "issue",
    [
        "weak",
        "stale",
        "outside",
        "person",
        "identity",
        "disjoint",
        "neighbour",
        "missing_tick",
    ],
)
def test_carrier_region_remains_a_veto(issue):
    raw, d, src = _scene("region")
    region = d["frames"][40]["players"][0]["position_region"]
    q = d["frames"][41]["players"][0]
    if issue == "weak":
        region["hud_badge_score"] = 0.4
    if issue == "stale":
        region["video_ms"] += 50
    if issue == "outside":
        region["center"] = [45, 30]
    if issue == "person":
        region["player_uid"] = "w"
    if issue == "identity":
        q["identity_candidates"] = ["u", "w"]
    if issue == "disjoint":
        q["support_ids"] = ["v-29"]
    if issue == "neighbour":
        q["position"] = [36, 30]
    if issue == "missing_tick":
        for i in (39, 41):
            d["frames"][i]["players"][0]["support_ids"] = ["v-38", "v-39", "v-41"]
    _unchanged(raw, d, src)


@pytest.mark.parametrize("issue", ["other", "persistent"])
def test_separation_rejects_conflicting_free_portraits(issue):
    raw, d, src = _scene("separation")
    box = raw["observations"][69 if issue == "persistent" else 63]["detections"][0]
    box["visual_identity_scores"] = {"v" if issue == "persistent" else "w": 0.94}
    _unchanged(raw, d, src)


@pytest.mark.parametrize("issue", ["absent", "conflict", "wrong_team"])
def test_colourless_tail_still_needs_the_portrait(issue):
    raw, d, src = _scene("outage")
    boxes = raw["observations"][22]["detections"]
    boxes[0].update(visual_identity_scores={}, visual_team_uid=None)
    if issue == "absent":
        boxes.pop(0)
    if issue == "conflict":
        boxes[0]["visual_identity_scores"] = {"v": 0.92}
    if issue == "wrong_team":
        boxes[0]["visual_team_uid"] = "B"
    _unchanged(raw, d, src)


def test_region_needs_a_matching_raw_sample():
    raw, d, src = _scene("region")
    raw["spike_carrier_samples"].clear()
    _unchanged(raw, d, src)
