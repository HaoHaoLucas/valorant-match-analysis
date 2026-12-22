"""Trace detours through measured overlaps without transferring identity."""

from copy import deepcopy
from math import pi, sin

import pytest

from src.vod_enrichment.trajectory_bracket_bends import repair
from test_trajectory_sustained import Floor


def _scene(mode="relay"):
    roster = [
        dict(player_uid=u, team_uid="A", agent=u) for u in ("lost", "first", "last")
    ]
    meta = dict(
        map_uid="m", asset_id="v", coordinate_space="plot_percent", roster=roster
    )
    frames, obs = [], []
    weak = mode == "weak"
    end = 45 if weak else 70
    for i in range(end + 6):
        x = 20 + 0.22 * i
        f = min(1, max(0, (i - 10) / (end - 10)))
        curve = 30 + 7 * sin(pi * f)
        sites = {"lost": [x, 30], "first": [x, curve], "last": [x, curve]}
        if mode == "relay":
            sites["first"][1] += max(0, f - 0.55) * 18
            sites["last"][1] += max(0, 0.45 - f) * 18
        else:
            sites["last"] = [x, 44]
        boxes = []
        states = []

        def add(oid, pos, person, team="A", confidence=0.96, score=0.95):
            boxes.append(
                dict(
                    detection_id=oid,
                    center_plot=pos,
                    visual_team_uid=team,
                    detector_score=confidence,
                    visual_identity_scores={person: score},
                )
            )

        for row in roster:
            u = row["player_uid"]
            oid = f"{u}-{i}"
            q = dict(
                player_uid=u,
                life_state="alive",
                life_segment_id=1,
                position_source="observed",
                identity_status="assigned",
                method="v2_track_assignment",
                observation_ids=[oid],
                position=sites[u],
            )
            if u == "lost" and 10 < i < end:
                if weak and i == 20:
                    q.update(position=[x, 43])
                    add(oid, q["position"], u, None, 0.33, 0.85)
                elif weak and i > 20:
                    q.update(
                        method="occluded_peer_prediction",
                        position_source="interpolated",
                        position=[x, 43],
                        identity_status="ambiguous",
                        observation_ids=[],
                        support_ids=["lost-20", "lost-45", f"last-{i}"],
                        predicted_peer_uid="last",
                        occlusion_anchors="bracketed",
                    )
                else:
                    q.update(
                        method="v2_bracket",
                        observation_ids=[],
                        identity_status="ambiguous",
                        position_source="interpolated",
                        support_ids=["lost-10", f"lost-{20 if weak else end}"],
                    )
            else:
                add(oid, q["position"], u)
            states.append(q)
        if not weak and 10 < i < end:
            add(
                f"free-{i}",
                [x, curve + 1],
                "lost",
                score=0.55 if mode == "single" else 0.1,
            )
        frames.append(
            dict(video_ms=i * 100, players=states, view_valid=True, round_uid="m-r001")
        )
        obs.append(dict(video_ms=i * 100, detections=boxes, view_valid=True))
    raw = dict(
        **meta,
        frames=deepcopy(frames),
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
    return raw, routes, src


@pytest.mark.parametrize("mode,count", [("single", 59), ("relay", 59), ("weak", 34)])
def test_only_ambiguous_geometry_changes(mode, count):
    raw, d, src = _scene(mode)
    original, before = deepcopy((raw, d))
    report = repair(raw, d, src, surface=Floor())
    assert report["applied_cells"] == count
    assert original == raw
    for i, (a, b) in enumerate(zip(before["frames"], d["frames"], strict=True)):
        if not 10 < i <= 10 + count:
            assert a == b
            continue
        assert a["players"][1:] == b["players"][1:]
        state = b["players"][0]
        assert state["identity_status"] == "ambiguous"
        assert not state["observation_ids"] and state["support_ids"]
        assert state["life_state"] == "alive" and state["life_segment_id"] == 1
        if mode == "weak":
            assert "lost-20" not in state["support_ids"]
    if mode == "weak":
        assert d["frames"][20]["players"][0]["rejected_observation_ids"] == ["lost-20"]
    assert d["frames"][28]["players"][0]["position"][1] > 34
    assert repair(raw, d, src, surface=Floor())["applied_cells"] == 0


@pytest.mark.parametrize("mode", ["single", "relay", "weak"])
@pytest.mark.parametrize(
    "issue",
    ["cut", "dead", "raw", "life", "human", "teleport", "break", "region", "support"],
)
def test_protected_spans_are_unchanged(mode, issue):
    raw, d, src = _scene(mode)
    p = d["frames"][18]["players"][0]
    if issue == "cut":
        d["frames"][18]["cut"] = True
    elif issue == "dead":
        p["life_state"] = "dead"
    elif issue == "raw":
        raw["frames"][18]["players"][0]["break_before"] = True
    elif issue == "life":
        p["life_segment_id"] = 2
    elif issue == "human":
        p["provenance"] = dict(human_confirmed=True)
    elif issue == "teleport":
        p["verified_displacement"] = True
    elif issue == "break":
        p["break_before"] = True
    elif issue == "region":
        p["position_region"] = {"center": [50, 30]}
    elif issue == "support":
        p["support_ids"] = ["lost-9"]
    before = deepcopy(d)
    assert not repair(raw, d, src, surface=Floor())["applied_cells"]
    assert d == before


@pytest.mark.parametrize(
    "issue", ["no_meeting", "no_secondary", "missing_peer", "ambiguous", "named"]
)
def test_overlap_needs_a_unique_measured_path(issue):
    raw, d, src = _scene("single" if issue == "ambiguous" else "relay")
    for i in range(11, 70):
        boxes = raw["observations"][i]["detections"]
        if issue == "no_secondary":
            boxes.pop()
        if issue == "named":
            boxes[-1]["named_pov_evidence"] = {"player_uid": "last"}
        if issue == "missing_peer":
            boxes[0]["detector_score"] = 0.2
        if issue == "no_meeting" and 32 <= i <= 48:
            boxes[1]["center_plot"][1] += 5
    if issue == "ambiguous":
        for f in d["frames"]:
            f["players"][2]["position"] = list(f["players"][1]["position"])
        for frame in raw["observations"]:
            for box in frame["detections"]:
                if box["detection_id"].startswith("last-"):
                    box["center_plot"] = list(
                        next(
                            b["center_plot"]
                            for b in frame["detections"]
                            if b["detection_id"].startswith("first-")
                        )
                    )
    assert not repair(raw, d, src, surface=Floor())["applied_cells"]


@pytest.mark.parametrize(
    "issue", ["team", "strong", "unrelated", "named", "unbracketed", "other"]
)
def test_weak_prediction_requires_the_exact_disputed_anchor(issue):
    raw, d, src = _scene("weak")
    box = raw["observations"][20]["detections"][0]
    state = d["frames"][26]["players"][0]
    if issue == "team":
        box["visual_team_uid"] = "A"
    elif issue == "strong":
        box["detector_score"] = 0.9
    elif issue == "named":
        box["named_pov_evidence"] = {"player_uid": "lost"}
    elif issue == "unrelated":
        state["support_ids"] = ["lost-10", "lost-45"]
    elif issue == "unbracketed":
        state["occlusion_anchors"] = "left"
    elif issue == "other":
        state["predicted_peer_uid"] = "first"
    assert not repair(raw, d, src, surface=Floor())["applied_cells"]


@pytest.mark.parametrize(
    "issue", [None, "prior_cut", "prior_break", "future_life", "peer_end", "foreign"]
)
def test_conditional_opening_and_shared_exit_need_continuous_support(issue):
    raw, d, src = _scene("single")
    frames = d["frames"]
    for f in frames[:11]:
        f["players"][0].update(life_state="unknown", conditional_alive=True)
    raw["observations"][10]["detections"][0]["visual_team_uid"] = None
    frames[70]["players"][0].update(
        position_source="group_shared",
        method="v2_visible_team_group",
        support_ids=["lost-71"],
        break_before=True,
        observation_ids=["first-70"],
    )
    for f in frames[11:70]:
        f["players"][0]["support_ids"] = ["lost-10", "lost-71"]
    if issue == "prior_cut":
        frames[8]["cut"] = True
    if issue == "prior_break":
        frames[10]["players"][0]["break_before"] = True
    if issue == "future_life":
        frames[71]["players"][0]["life_segment_id"] = 2
    if issue == "peer_end":
        frames[70]["players"][1]["break_before"] = True
    if issue == "foreign":
        frames[70]["players"][0]["support_ids"] = ["last-71"]
    before = deepcopy(d)
    receipt = repair(raw, d, src, surface=Floor())
    if issue:
        assert not receipt["applied_cells"]
        assert before == d
    else:
        assert receipt["applied_cells"] == 59
        assert frames[:11] == before["frames"][:11]
        assert frames[70:] == before["frames"][70:]


@pytest.mark.parametrize("issue", ["center", "peer_break", "assigned", "observed"])
def test_weak_prediction_preserves_conflicting_evidence(issue):
    raw, d, src = _scene("weak")
    frames = d["frames"]
    if issue == "center":
        frames[20]["players"][0]["position"] = [23, 29]
    if issue == "peer_break":
        frames[19]["players"][2]["break_before"] = True
    if issue == "assigned":
        frames[32]["players"][0]["identity_status"] = "assigned"
    if issue == "observed":
        frames[16]["players"][0]["observation_ids"] = ["lost-20"]
    before = deepcopy(d)
    assert not repair(raw, d, src, surface=Floor())["applied_cells"]
    assert before == d


def test_shared_exit_cannot_lose_life_confirmation_at_the_join():
    raw, d, src = _scene("single")
    d["frames"][70]["players"][0].update(
        position_source="group_shared",
        method="v2_visible_team_group",
        support_ids=["lost-71"],
        observation_ids=["first-70"],
        break_before=True,
        life_state="unknown",
        conditional_alive=True,
    )
    for f in d["frames"][11:70]:
        f["players"][0]["support_ids"] = ["lost-10", "lost-71"]
    before = deepcopy(d)
    assert not repair(raw, d, src, surface=Floor())["applied_cells"]
    assert before == d


@pytest.mark.parametrize("mode", ["single", "relay"])
def test_two_hidden_players_cannot_claim_the_same_spare_portraits(mode):
    raw, d, src = _scene(mode)
    # All three inputs share the same roster in _scene.
    raw["roster"].append(dict(player_uid="second", team_uid="A", agent="second"))
    for i, obs in enumerate(raw["observations"]):
        for doc in (raw, d):
            players = doc["frames"][i]["players"]
            second = deepcopy(players[0])
            second["player_uid"] = "second"
            for key in ("observation_ids", "support_ids"):
                if key in second:
                    second[key] = [
                        oid.replace("lost-", "second-") for oid in second[key]
                    ]
            players.append(second)
        if 10 < i < 70:
            score = 0.45 if mode == "single" else 0.1
            obs["detections"][-1]["visual_identity_scores"] = dict(
                lost=score, second=score
            )
        else:
            box = deepcopy(obs["detections"][0])
            box.update(
                detection_id=f"second-{i}", visual_identity_scores={"second": 0.95}
            )
            obs["detections"].append(box)
    before = deepcopy(d)
    receipt = repair(raw, d, src, surface=Floor())
    assert not receipt["applied_cells"]
    assert len(receipt["windows"]) == 2
    assert all(w["status"] == "conflicting_evidence" for w in receipt["windows"])
    assert before == d
