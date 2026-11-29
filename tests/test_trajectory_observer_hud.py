import hashlib
from copy import deepcopy

import cv2
import numpy as np
import pytest

from src.vod_enrichment import trajectory_observer_hud as hud
from src.vod_enrichment.trajectory_upstream import apply_pov_bindings
from src.vod_enrichment.trajectory_v2 import prepare, recover
from test_trajectory_v2 import clip


ROSTER = [
    dict(player_uid="h", team_uid="CGN", name="shinnok", agent="hush"),
    dict(player_uid="s", team_uid="CGN", name="Serial", agent="skye"),
    dict(player_uid="other", team_uid="PROJ", name="Lime", agent="hush"),
    dict(player_uid="n", team_uid="PROJ", name="Narky", agent="neon"),
]


@pytest.mark.parametrize("text,confidence,expected", [
    ("CGN shinnok", .99, "h"), ("CGNSerial", .99, "s"), ("Serial", .99, "s"),
    ("NotSerial", .99, None), ("Other Serial", .99, None), ("PROJ Serial", .99, None), ("watching player Serial", .99, None),
    ("CGN Serial", .60, None), ("", .98, None),
])
def test_pov_name_requires_exact_roster_read(text, confidence, expected):
    engine = lambda *args, **kwargs: ([[text, confidence]], None)
    names = hud._names(ROSTER)
    crop = np.zeros((10, 40, 3), np.uint8)
    assert hud.read_pov_name(crop, engine, names) == expected
    names["serial"].add("other")
    assert hud.read_pov_name(crop, lambda *a, **k: ([["Serial", .99]], None), names) is None


def test_names_do_not_carry_over_unreadable_frames_cuts_or_large_pts_gaps():
    frames = [{"video_ms": t, "_pov_name": uid} for t, uid in
              [(0, "h"), (100, "h"), (140, None), (180, "h"), (210, "s"), (400, "s")]]
    hud.confirm_names(frames)
    assert [f.get("pov_nameplate", {}).get("player_uid") for f in frames] == ["h", "h", None, None, None, None]


def test_team_bars_need_two_sided_agreement_across_a_valid_interval():
    def report():
        return {"intervals": [dict(start_ms=a, end_ms=b, status="insufficient_paired_named_hud")
                              for a,b in [(0, 900), (1000, 1300)]]}

    votes = [(t, uid, color, f"{t}:{uid}") for t in (0, 540, 1000, 1220)
             for uid, color in (("s", "teal"), ("n", "red"))]
    r = report()
    hud.resolve_team_bars(r, votes, ROSTER)
    assert r["intervals"][0]["mapping"]["red"]["team_uid"] == "PROJ"
    assert len(r["intervals"][0]["witnesses"]) == 4
    assert "mapping" not in r["intervals"][1]
    for bad in [votes[::2], votes + [(210, "n", "teal", "conflicting")]]:
        r = report()
        hud.resolve_team_bars(r, bad, ROSTER)
        assert all("mapping" not in i for i in r["intervals"])


def test_bar_templates_check_hash_color_location_and_nonmirrored_roster(tmp_path):
    image = np.random.default_rng(2).integers(0, 255, (11, 13, 3), dtype=np.uint8)
    path = tmp_path / "skye.png"
    cv2.imwrite(str(path), image)
    pin = {"path": path, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    layout = {"team_bars": {"teal": [0, 0, 100, 40], "red": [100, 0, 100, 40], "portrait_height": 11}}
    reader = hud.ObserverHUD(layout, ROSTER, {"skye": pin})
    patch = np.full((25, 60, 3), (11, 150, 65), dtype=np.uint8)
    patch[2:13, 3:16] = image
    assert reader.bar_player(patch, "teal", [("skye", image)]) == "s"
    assert reader.bar_player(patch, "red", [("skye", image)]) is None
    assert reader.bar_player(patch, "teal", [("hush", image)]) is None
    assert reader.bar_player(patch, "teal", [("skye", image), ("neon", image)]) is None
    with pytest.raises(ValueError, match="checksum"):
        hud.ObserverHUD(layout, ROSTER, {"skye": dict(pin, sha256="0"*64)})


@pytest.mark.parametrize("selected", [True, False])
def test_solver_excludes_competing_high_score_when_spectated_player_is_named(selected):
    raw = clip([[(10, {"b": .99}), (70, {"a": .999})]])
    obs = raw["observations"][0]
    obs["pov_nameplate"] = {"player_uid": "a", "corroborating_ms": 30}
    actual, false_match = obs["detections"]
    false_match["mirror_candidate"] = {"uids": ["a", "b"], "color": "teal", "agent": "hush"}
    for det in obs["detections"]:
        det["visual_identity_scores"] = dict(det["identity_scores"])
    if selected:
        actual["named_pov_evidence"] = dict(obs["pov_nameplate"], video_ms=0)
    for p in raw["roster"]:
        p.update(team_uid=p["player_uid"], agent="hush")
    evidence = {d["detection_id"]: {"scores": dict(d["identity_scores"])} for d in obs["detections"]}
    bindings = {false_match["detection_id"]: "a"}
    apply_pov_bindings([obs], raw["roster"], evidence, bindings)
    if not selected:
        # Another broadcast may have a readable nameplate but no white wedge.
        assert bindings == {false_match["detection_id"]: "a"}
        assert false_match["visual_identity_scores"]["a"] == .999
        assert prepare(raw)[5][0][1][1].eligible_uids is None
        return
    assert false_match["detection_id"] not in bindings
    assert "a" not in false_match["visual_identity_scores"]
    assert "mirror_candidate" not in false_match
    # Supplemental appearance can introduce a fresh soft vote; solver eligibility still applies.
    false_match["identity_scores"]["a"] = 1.
    unscoped = prepare(deepcopy(raw))[5][0][1]
    assert "a" not in unscoped[1].eligible_uids
    assert unscoped[0].eligible_uids == {"a"}
    assert actual["visual_team_uid"] == "a"
    assert bindings[actual["detection_id"]] == "a"
    raw["minimap_team_uid"] = "a"
    a, b = recover(raw)["frames"][0]["players"]
    assert a["position"] == [10, 20]
    assert b["position"] is None


@pytest.mark.parametrize("step_ms", [100, 200])
def test_team_fallbacks_cannot_reassign_a_named_selection_to_a_teammate(step_ms):
    from test_trajectory_v2_team_groups import example
    from src.vod_enrichment.trajectory_v2_team_groups import apply_team_groups

    raw, routes, source = example()
    for i, (ob, frame) in enumerate(zip(raw["observations"], routes["frames"])):
        ob["video_ms"] = frame["video_ms"] = i * step_ms
        if 0 < i < 8:
            ob["pov_nameplate"] = {"player_uid": "a"}
            ob["detections"].append(dict(
                detection_id=f"sel-{i}", center_plot=[88, 88], visual_team_uid="A",
                named_pov_evidence={"player_uid": "a"},
            ))
    assert apply_team_groups(raw, routes, source) == 0
    assert routes["frames"][4]["players"][0]["position_source"] == "prior_only"


def test_selected_marker_cannot_vote_for_team_color(monkeypatch):
    from src.vod_enrichment import trajectory_upstream as upstream
    from src.vod_enrichment import trajectory_selected_marker as marker
    from types import SimpleNamespace

    monkeypatch.setattr(marker, "selected_marker", lambda *_: 0)
    monkeypatch.setattr(upstream, "detect_batch", lambda *_: [[(np.array([18., 18.]), .99)]])
    obs = dict(round_uid="r", video_ms=0, view_valid=True, detections=[])
    frame = dict(pov_nameplate={"player_uid": "s", "corroborating_ms": 33},
                 players=[dict(player_uid=p["player_uid"], life_state="alive") for p in ROSTER])
    pred = dict(identity_probabilities={"skye": .999, "neon": .001}, readability_probability=.99)
    portrait = SimpleNamespace(predict_batch=lambda _: [pred])
    color = SimpleNamespace(predict_batch=lambda _: [dict(color="red", probabilities={"red": .99, "teal": .01})])
    source = dict(observer_hud={"name_rect": [1,1,1,1]}, roster=ROSTER, avatar_diameter_px=12,
                  measurement_id="native", crop_margin=1.1, registration={"rect": [0,0,40,40], "homography": np.eye(3).tolist()})
    mapping = dict(round_uid="r", intervals=[])
    upstream.observe([(obs, np.zeros((40,40,3), np.uint8), frame, 0)], None, portrait, color,
                     source, mapping, "cpu", None, True, collect_colors=True)
    assert obs["detections"][0]["named_pov_evidence"]["player_uid"] == "s"
    assert "_color_input" not in obs["detections"][0]
