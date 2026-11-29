from copy import deepcopy

import numpy as np
import pytest

from src.vod_enrichment.trajectory_team_color_chain import (
    complete_mapping,
    feed_witnesses,
)
from src.vod_enrichment.trajectory_mirror_candidates import mirror_candidates
from src.vod_enrichment.trajectory_round_team_mapping import mapped_detail
from src.vod_enrichment.trajectory_sidebar_colors import read_sidebar
from src.vod_enrichment.trajectory_upstream import rebind_colors


ROSTER = [
    dict(player_uid=u, team_uid=team, agent=agent, name=u)
    for u, team, agent in [
        ("aa", "A", "sage"),
        ("ab", "A", "omen"),
        ("ba", "B", "neon"),
        ("bb", "B", "omen"),
    ]
]


def fixture():
    frames, observations = [], []
    for t in [0, 600, 1200]:
        p = [
            dict(player_uid=m["player_uid"], life_state="alive", position=None)
            for m in ROSTER
        ]
        frames.append(dict(video_ms=t, round_uid="r", view_valid=True, players=p))
        detections = []
        for j, (agent, color) in enumerate(
            [("sage", "teal"), ("neon", "red"), ("omen", "red")]
        ):
            det = dict(
                detection_id=f"{t}:{j}",
                center_plot=[10 * j, 20],
                detector_score=0.9,
                _color_input=dict(
                    portrait={agent: 0.995, "non_player": 0.005},
                    label=color,
                    colors={color: 0.99, ("teal" if color == "red" else "red"): 0.01},
                    isolated=True,
                    eligible=True,
                    readability=0.99,
                ),
            )
            detections.append(det)
        observations.append(
            dict(video_ms=t, round_uid="r", view_valid=True, detections=detections)
        )
    report = dict(
        round_uid="r",
        intervals=[
            dict(
                start_ms=0,
                end_ms=1200,
                status="insufficient_paired_named_hud",
                claims={},
                mapping={},
            )
        ],
    )
    return frames, observations, report


def test_portraits_resolve_mirrors_and_preserve_provenance():
    frames, obs, report = fixture()
    complete_mapping(report, obs, frames, ROSTER, None, None)
    pair = mapped_detail(obs[0], {}, report)["team_bindings"]
    assert (
        pair["red"]["team_uid"] == "B" and pair["red"]["method"] == "unique_portraits"
    )
    bindings = {}
    rebind_colors(
        obs, {f["video_ms"]: (f, 0) for f in frames}, ROSTER, report, None, bindings
    )
    det = obs[1]["detections"][-1]
    assert det["visual_identity_scores"]["bb"] > 0.98
    assert det["visual_identity_scores"]["ab"] < 0.02
    assert bindings[det["detection_id"]] == "bb"


def feed(uid, color):
    return dict(
        player_uid=uid,
        readings=[dict(video_ms=t, player_uid=uid, color=color) for t in (0, 600)],
    )


def test_killfeed_requires_independent_names_and_consistent_victim_side():
    f, o, r = fixture()
    for ob in o:
        ob["detections"] = []
    event = feed("aa", "teal")
    mismatch = deepcopy(event)
    mismatch["readings"][1]["color"] = "red"
    assert not feed_witnesses(dict(events=[mismatch]))
    complete_mapping(r, o, f, ROSTER, dict(events=[event, event]), None)
    assert not r["intervals"][0]["mapping"]
    complete_mapping(r, o, f, ROSTER, dict(events=[event, feed("bb", "red")]), None)
    assert r["intervals"][0]["method"] == "named_killfeed"


@pytest.mark.parametrize("conflict", ["known", "cross_source", "replay"])
def test_conflicts_and_replays_do_not_propagate(conflict):
    f, o, r = fixture()
    evidence = None
    if conflict == "known":
        r["intervals"][0]["claims"] = {"teal": ["B"]}
    elif conflict == "cross_source":
        evidence = dict(events=[feed("aa", "red"), feed("bb", "teal")])
    else:
        r["intervals"][0]["end_ms"] = 600
        r["intervals"].append(
            dict(
                start_ms=1200,
                end_ms=1200,
                mapping={},
                status="insufficient_paired_named_hud",
            )
        )
        f.insert(2, dict(video_ms=900, validity=dict(broadcast_replay=True)))
    complete_mapping(r, o, f, ROSTER, evidence, None)
    assert not r["intervals"][-1]["mapping"]


def test_sidebar_samples_local_color_and_requires_consensus():
    f, o, r = fixture()
    for ob in o:
        ob["detections"] = []
    im = np.zeros((200, 400, 3), dtype=np.uint8)
    im[94:97, 31:74] = (170, 170, 10)
    im[94:97, -47:-4] = (5, 5, 170)

    def ocr(panel):
        uid = "aa" if panel[:, :, 0].max() > 50 else "bb"
        return [([[10, 20], [30, 20], [30, 30], [10, 30]], uid, 0.99)], None

    def read(ts):
        return [v for t in ts for v in read_sidebar(im, ROSTER, t, ocr)]

    complete_mapping(r, o, f, ROSTER, None, read)
    assert (
        r["intervals"][0]["method"] == "sidebar_ocr"
        and r["intervals"][0]["mapping"]["red"]["team_uid"] == "B"
    )


def test_unbound_mirror_positions_remain_separate_and_interpolate_only_inside_a_track():
    f, o, r = fixture()
    f = f[:1] + [dict(deepcopy(f[0]), video_ms=t) for t in (33, 67)]
    o = [dict(deepcopy(o[0]), video_ms=t) for t in (0, 67)]
    for ob in o:
        boxes = ob["detections"]
        boxes[0]["_color_input"] = dict(
            boxes[-1]["_color_input"], label="teal", colors={"teal": 1, "red": 0}
        )
        ob["detections"] = [boxes[0], boxes[-1]]
    rebind_colors(o, {f0["video_ms"]: (f0, 0) for f0 in f}, ROSTER, r, None, {})
    assert mirror_candidates(dict(observations=o), dict(frames=f)) == 6
    p = f[1]["players"][1]
    assert p["position"] is None and p["identity_status"] == "ambiguous"
    assert len(p["position_candidates"]) == 2 and all(
        t["position_source"] == "interpolated" for t in f[1]["unbound_tracks"]
    )


def test_unbound_mirror_track_cannot_bridge_identity_conflict():
    frames, observations, _ = fixture()
    frame = frames[0]
    uid = frame["players"][0]["player_uid"]
    frames = [dict(deepcopy(frame), video_ms=t) for t in (0, 33, 67)]
    frames[1]["players"][0].update(identity_conflict=True)
    raw = {"observations": [
        dict(video_ms=t, detections=[
            dict(detection_id=f"mirror-{t}", center_plot=[10, 10],
                 mirror_candidate=dict(color="teal", agent="omen", uids=[uid])),
        ]) for t in (0, 67)
    ]}
    assert mirror_candidates(raw, {"frames": frames}) == 2
    assert "position_candidates" not in frames[1]["players"][0]
    assert [frames[i]["unbound_tracks"][0]["track_id"] for i in (0, 2)] == [
        "mirror-0", "mirror-67",
    ]


def test_disagreeing_portrait_witnesses_block_lower_priority_mapping():
    frames, observations, report = fixture()
    for ob in observations:
        vote = ob["detections"][1]["_color_input"]
        vote.update(label="teal", colors={"teal": 0.99, "red": 0.01})
    complete_mapping(
        report,
        observations,
        frames,
        ROSTER,
        {"events": [feed("aa", "teal"), feed("bb", "red")]},
        None,
    )
    assert not report["intervals"][0]["mapping"]


def test_lazy_feed_scans_only_when_portraits_cannot_resolve():
    frames, observations, report = fixture()
    scans = []

    def scan():
        scans.append(True)
        return {"events": [feed("aa", "teal"), feed("bb", "red")]}

    complete_mapping(deepcopy(report), observations, frames, ROSTER, scan, None)
    assert not scans
    complete_mapping(report, [], frames, ROSTER, scan, None)
    assert scans == [True]
    assert report["intervals"][0]["method"] == "named_killfeed"


def test_five_mirrors_keep_ten_distinct_tracks_until_two_named_victims_resolve_sides():
    frames, observations, report = fixture()
    agents = ("omen", "sage", "neon", "cypher", "sova")
    roster = [
        dict(player_uid=team + agent, team_uid=team, agent=agent, name=team + agent)
        for team in ("A", "B")
        for agent in agents
    ]
    for frame, obs in zip(frames, observations, strict=True):
        frame["players"] = [
            dict(player_uid=p["player_uid"], life_state="alive", position=None)
            for p in roster
        ]
        template = obs["detections"][0]
        boxes = []
        for j, p in enumerate(roster):
            color = "red" if p["team_uid"] == "A" else "teal"
            det = deepcopy(template)
            det.update(detection_id=f"{obs['video_ms']}:{j}", center_plot=[j * 7, 10])
            det["_color_input"].update(
                portrait={p["agent"]: 0.999}, label=color, colors={color: 1.0}
            )
            boxes.append(det)
        obs["detections"] = boxes
    complete_mapping(report, observations, frames, roster, None, None)
    assert not report["intervals"][0]["mapping"]
    resolved = deepcopy(report)
    complete_mapping(
        resolved,
        observations,
        frames,
        roster,
        {"events": [feed("Aomen", "red"), feed("Bneon", "teal")]},
        None,
    )
    assert resolved["intervals"][0]["mapping"]["red"]["team_uid"] == "A"
    rebind_colors(
        observations, {f["video_ms"]: (f, 0) for f in frames}, roster, report, None, {}
    )
    mirror_candidates({"observations": observations}, {"frames": frames})
    for f in frames:
        assert len(f["unbound_tracks"]) == 10
        assert all(
            p["position"] is None and len(p["position_candidates"]) == 2
            for p in f["players"]
        )
