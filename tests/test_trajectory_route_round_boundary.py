import numpy as np
import pytest

from src.vod_enrichment import trajectory_route_round_boundary as boundary


def scenario():
    roster = [
        dict(player_uid=str(i), team_uid="blue" if i < 2 else "red") for i in range(4)
    ]
    observations, frames = [], []
    for t in range(0, 1001, 200):
        states, detections = [], []
        for i in range(4):
            x, y = (10 + i, 40) if t < 400 else ((45 + i, 5) if i < 2 else (55 + i, 94))
            key = f"{t}-{i}"
            states.append(
                dict(
                    player_uid=str(i),
                    position=[x, y],
                    position_source="observed",
                    identity_status="assigned",
                    observation_ids=[key],
                    life_state="alive",
                )
            )
            detections.append(dict(detection_id=key, center_px=[x, y]))
        frames.append(
            dict(round_uid="match-r003", video_ms=t, view_valid=True, players=states)
        )
        observations.append(
            dict(
                round_uid="match-r003",
                video_ms=t,
                view_valid=True,
                detections=detections,
            )
        )
    return dict(roster=roster, frames=frames), observations


@pytest.mark.parametrize(
    "issue", [None, "single_player", "cut", "same_team", "source_unavailable"]
)
def test_guard_requires_team_respawn_on_visible_contiguous_video(issue):
    bundle, observations = scenario()
    if issue == "single_player":
        for f in bundle["frames"][:2]:
            for i in range(1, 4):
                f["players"][i]["position"] = bundle["frames"][2]["players"][i][
                    "position"
                ]
    if issue == "cut":
        bundle["frames"].insert(
            2, dict(bundle["frames"][1], video_ms=300, view_valid=False)
        )
    if issue == "same_team":
        for p in bundle["roster"]:
            p["team_uid"] = "one"
    if issue == "source_unavailable":
        observations[2]["detections"] = []
    candidates = list(boundary._brackets(bundle, observations))
    assert [(row[0], row[1]) for row in candidates] == ([] if issue else [(200, 400)])


def test_clock_requires_outgoing_round_and_consistent_buy_clock():
    valid = [(0, 3, 0), (500, 3, 29), (1000, 4, 28)]
    assert boundary._clock_reset(valid, 3, 400)
    assert not boundary._clock_reset(valid, 4, 400)
    assert not boundary._clock_reset(valid[:2] + [(1000, 3, 28)], 3, 400)
    assert not boundary._clock_reset(valid[:2] + [(1000, 4, 35)], 3, 400)


@pytest.mark.parametrize("mixed", [False, True])
def test_native_switch_requires_all_respawn_centers_to_change_together(
    monkeypatch, mixed
):
    times = [0, 16, 33, 50, 66]
    images = [np.zeros((40, 40, 3), np.uint8) for _ in times]
    for i in (2, 3, 4):
        images[i][6:15, 6:15] = 100
        if not mixed or i > 2:
            images[i][26:35, 26:35] = 120
    monkeypatch.setattr(boundary, "_crops_at", lambda *args: zip(times, images))
    source = dict(
        media_path="unused",
        registration=dict(rect=[0, 0, 40, 40]),
        avatar_diameter_px=8,
    )
    assert boundary._switch_time(
        source, times, {"first": [10, 10], "second": [30, 30]}
    ) == (None if mixed else 33)


def test_outside_round_preserves_native_timestamps_and_minimap_layout():
    old = dict(
        round_uid="match-r003",
        frame_id="one",
        video_ms=2010,
        view_valid=True,
        validity=dict(layout_valid=True, registration_valid=True),
        players=[dict(player_uid="a", position=[40, 95])],
    )
    new = boundary.outside_round(old)
    assert new["frame_id"] == old["frame_id"] and new["video_ms"] == old["video_ms"]
    assert new["validity"] == dict(
        layout_valid=True, registration_valid=True, round_valid=False
    )
    assert (
        new["players"][0]["life_state"] == "unknown"
        and new["players"][0]["position"] is None
    )
    assert old["players"][0]["position"] == [40, 95]


def test_staggered_readings_confirm_the_same_two_team_spawn():
    bundle, obs = scenario()
    # A different icon is readable on successive samples after the switch.
    # Extend the confirming window with two samples before dropping a name.
    from copy import deepcopy

    for i in (1200, 1400):
        f = deepcopy(bundle["frames"][-1])
        f["video_ms"] = i
        bundle["frames"].append(f)
        ob = deepcopy(obs[-1])
        ob["video_ms"] = i
        obs.append(ob)
    for j in (3, 4):
        bundle["frames"][j]["players"][0]["position"] = None
    got = list(boundary._brackets(bundle, obs))
    assert [(lo, hi) for lo, hi, _, _ in got] == [(200, 400)]
    assert "0" in got[0][2]
    # A spectator cut during the staggered readings invalidates the extra witness.
    bundle["frames"].insert(
        5, dict(bundle["frames"][4], video_ms=900, view_valid=False)
    )
    assert list(boundary._brackets(bundle, obs)) == []


def test_delayed_title_matches_elapsed_buy_clock():
    immediate = [(100, 14, 0), (950, 14, 29), (1280, 14, 29)]
    late = [(16000, 15, 14), (17000, 15, 13)]
    assert boundary._delayed_title(immediate, late, 14, 700)
    assert not boundary._delayed_title(immediate, late[:1], 14, 700)
    assert not boundary._delayed_title(
        immediate, [(16000, 14, 14), (17000, 14, 13)], 14, 700
    )
    assert not boundary._delayed_title(
        immediate, [(16000, 15, 29), (17000, 15, 28)], 14, 700
    )
    assert not boundary._delayed_title([(100, 14, 12), *immediate[1:]], late, 14, 700)


@pytest.mark.parametrize(
    "issue",
    [None, "one_team", "cut", "already_at_spawn", "no_prior_name", "duplicate_id"],
)
def test_sparse_end_needs_two_new_spawn_groups_and_an_earlier_player(issue):
    b, probes = scenario()
    # The closing scoreboard prevents recognition of the last sample of round 3.
    for p in b["frames"][1]["players"]:
        p["position"] = None
    if issue == "one_team":
        b["frames"][2]["players"][2]["position"] = None
    if issue == "cut":
        b["frames"][1]["view_valid"] = False
    if issue == "already_at_spawn":
        b["frames"][1]["players"][0]["position"] = b["frames"][2]["players"][0][
            "position"
        ]
    if issue == "no_prior_name":
        for p in b["frames"][0]["players"]:
            p["position"] = None
    if issue == "duplicate_id":
        b["frames"][2]["players"][0]["observation_ids"] = b["frames"][2]["players"][1][
            "observation_ids"
        ]
    matches = [(lo, hi) for lo, hi, _, _ in boundary._spawn_after_sparse_end(b, probes)]
    assert matches == ([] if issue else [(200, 400)])


@pytest.mark.parametrize(
    "issue", [None, "no_winner", "wrong_round", "human", "no_switch", "only_one_clock"]
)
def test_delayed_scoreboard_uses_native_spawn_frame(monkeypatch, issue):
    import sys
    from types import SimpleNamespace

    b, obs = scenario()
    for p in b["frames"][1]["players"]:
        p["position"] = None
    if issue == "human":
        b["frames"][-1]["players"][0]["provenance"] = {"human_confirmed": True}
    monkeypatch.setattr(boundary, "find_spec", lambda name: True)
    monkeypatch.setitem(
        sys.modules, "rapidocr_onnxruntime", SimpleNamespace(RapidOCR=lambda **kw: None)
    )
    monkeypatch.setattr(
        boundary, "_round_win_title", lambda *args: issue != "no_winner"
    )
    monkeypatch.setattr(
        boundary,
        "read_face",
        lambda o, img: {"round_ocr": 5 if issue == "wrong_round" else 4, "seconds": 28},
    )
    for f, o in zip(b["frames"], obs):
        f["video_ms"] += 1000
        o["video_ms"] += 1000
    monkeypatch.setattr(
        boundary, "_switch_time", lambda *args: None if issue == "no_switch" else 1400
    )

    def frames(path, start, stop, fps):
        if fps == 3:
            return [(600, None), (1000, None)]
        return (
            [(2000, None)]
            if issue == "only_one_clock"
            else [(2000, None), (2500, None)]
        )

    monkeypatch.setattr(boundary, "video_frames", frames)
    result = boundary.detect(
        b,
        {
            "media_path": "match.mp4",
            "avatar_diameter_px": 15,
            "registration": {"rect": [0, 0, 100, 100]},
        },
        obs,
    )
    if issue:
        assert result is None
    else:
        assert result["next_round_start_ms"] == 1400
        assert len(result["spawn_detection_ids"]) == 4
        assert result["clock_readings"][-1][0] == 2500
