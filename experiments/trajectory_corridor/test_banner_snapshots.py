"""End-to-end clock and capture boundaries for optional supervision."""

from copy import deepcopy
from hashlib import sha256
import json

import pytest

from src.vod_enrichment.trajectory_clock import ClockPolicy

from .banner_snapshots import align_banner_snapshots, snapshot_windows


def _snapshot(t, pid):
    return dict(type="snapshot", actorId=pid, t=t, pos={"x": 0, "y": 0})


@pytest.fixture
def capture():
    mid = "41-m2"
    key = mid + "-r004"
    media = "a" * 64
    roster = [dict(player_uid=f"{mid}-{i}") for i in range(10)]
    frames = [
        dict(round_uid=key, video_ms=t, view_valid=True, players=[])
        for t in range(2000, 13500, 50)
    ]
    feed = dict(round_uid=key, asset_id="game", events=[])
    provenance = dict(media_sha256=media, matched_replay_positions_used=False)
    raw = dict(
        map_uid=mid,
        asset_id="game",
        roster=roster,
        frames=frames,
        provenance=provenance,
        killfeed_evidence=feed,
        observations=[],
    )
    route = dict(
        mode="video_only",
        map_uid=mid,
        asset_id="game",
        roster=deepcopy(roster),
        frames=deepcopy(frames),
        provenance=dict(
            upstream=deepcopy(provenance),
            engine="v2_offline_assignment",
            video_recovery={"pipeline": "v2"},
        ),
    )
    timer = dict(
        media_sha256=media,
        round_uid=key,
        start_ms=2000,
        readings=[(t, 99 - (t - 2000) // 1000) for t in range(2025, 9000, 50)],
    )
    events = [_snapshot(29999, "1"), _snapshot(31000, "1")]
    episodes = []
    for i, t in enumerate((34000, 36000)):
        onset = t - 28000 + 100
        uid = roster[i]["player_uid"]
        first = onset + 250
        events.append(dict(type="kill", t=t, targetId=i))
        feed["events"].append(
            dict(
                player_uid=uid,
                video_ms=first,
                last_seen_ms=first + 200,
                source="named_opponent_killfeed",
                readings=[dict(video_ms=first), dict(video_ms=first + 200)],
            )
        )
        episodes.append(
            dict(
                player_uid=uid,
                original_ms=first,
                first_read_ms=first,
                onset_ms=onset,
                previous_ms=onset - 50,
                event_indices=[i],
                reason=None,
            )
        )
    events.extend([_snapshot(35025, "2"), _snapshot(35025, "3"), _snapshot(36500, "4")])
    replay = dict(
        roster={str(i): {} for i in range(10)},
        rounds=[dict(roundNum=4, freezetimeEndT=30000, events=events)],
    )
    return raw, route, replay, episodes, timer


def _baseline(route):
    return dict(
        round_uid="41-m2-r004",
        pipeline="v2",
        media_sha256="a" * 64,
        routes_sha256=sha256(json.dumps(route, separators=(",", ":")).encode()).hexdigest(),
    )


def _receipt(args, baseline=None):
    return align_banner_snapshots(
        *args,
        baseline_receipt=baseline or _baseline(args[1]),
        reference_map_id="41-m2",
        policy=ClockPolicy(latency_ms=100),
        phase_latency_ms=300,
    )


def test_candidate_breakpoints_cannot_move_a_reference_window(capture):
    route = capture[1]
    baseline = _baseline(route)
    route["frames"][99]["players"].append({"break_before": True})
    with pytest.raises(ValueError, match="Unmatched frozen"):
        _receipt(capture, baseline)
    route["provenance"]["engine"] = "candidate"
    with pytest.raises(ValueError, match="video-only V2"):
        _receipt(capture)


def test_alignment_is_coordinate_independent_and_reuses_unmodified_grid(capture):
    saved = deepcopy(capture)
    result = _receipt(capture)
    assert saved == capture
    assert result["sync"]["offset"] == -28000
    assert result["audit"]["latency_ms"] == 100
    assert result["phase_latency_ms"] == 300
    early, interior, late = result["windows"]
    assert early["pts"] == 3000 and not early["strict"]
    assert interior["strict"] and interior["event_indices"] == [4, 5]
    assert interior["bracket_ms"] == (7000, 7050)
    assert interior["pts"] == 7050 and interior["dt"] == 25
    assert interior["timing_uncertainty_ms"] is None
    assert late["reason"] == "outside_clock" and late["pts"] is None
    for event in capture[2]["rounds"][0]["events"]:
        event.pop("pos", None)
    assert _receipt(capture) == result


@pytest.mark.parametrize("kind", ["media", "round", "grid", "roster", "provenance"])
def test_clock_cannot_be_replayed_on_another_recording(capture, kind):
    _, route, replay, _, timer = capture
    if kind == "media":
        timer["media_sha256"] = "b" * 64
    if kind == "round":
        timer["round_uid"] = "41-m2-r005"
    if kind == "grid":
        route["frames"][-1]["video_ms"] -= 1
    if kind == "roster":
        replay["roster"].pop("1")
    if kind == "provenance":
        route["provenance"]["upstream"]["matched_replay_positions_used"] = True
    with pytest.raises(ValueError, match="Unmatched"):
        _receipt(capture)


def test_no_supervision_when_countdown_or_anchor_span_fails(capture):
    raw, _, _, episodes, timer = capture
    ticks = timer["readings"]
    timer["readings"] = []
    rejected = _receipt(capture)
    assert rejected["audit"]["reason"] == "insufficient_edges"
    assert rejected["sync"] is None and rejected["windows"] == []
    timer["readings"] = ticks
    episodes[1]["reason"] = "incomplete_onset"
    rejected = _receipt(capture)
    assert rejected["audit"]["reason"]
    assert not rejected["windows"]
    assert len(raw["killfeed_evidence"]["events"]) == 2


@pytest.mark.parametrize("source", ["raw", "interval", "between"])
def test_original_replay_veto_survives_a_live_route(capture, source):
    raw, _, _, _, timer = capture
    timer["readings"] = [(t, 99 - (t - 2000) // 1000) for t in range(2025, 12000, 50)]
    if source == "raw":
        frame = next(f for f in raw["frames"] if f["video_ms"] == 7050)
        frame["validity"] = {"broadcast_replay": True}
    else:
        raw["broadcast_replay_intervals_ms"] = [
            (7040, 7060) if source == "interval" else (7030, 7040)
        ]
    window = _receipt(capture)["windows"][1]
    assert window["pts"] == 7050 and not window["view_valid"]
    assert window["reason"] == ("hidden_minimap" if source == "raw" else "broadcast_replay")


def test_snapshot_actor_must_be_in_the_bound_roster(capture):
    capture[2]["rounds"][0]["events"][4]["actorId"] = "unknown"
    with pytest.raises(ValueError, match="Snapshot actor"):
        _receipt(capture)


def test_timer_cannot_borrow_countdown_edges_from_a_replay(capture):
    capture[0]["broadcast_replay_intervals_ms"] = [(2400, 5550)]
    receipt = _receipt(capture)
    assert receipt["audit"]["reason"] == "insufficient_edges"
    assert receipt["sync"] is None and not receipt["windows"]


def test_nearest_hidden_frame_is_not_replaced_and_gaps_are_recorded():
    frames = [
        dict(video_ms=t, view_valid=True, players=[], cut=t == 120)
        for t in [0, 60, 120, 420]
    ]
    rnd = dict(freezetimeEndT=0, events=[_snapshot(t, "p") for t in [105, 260]])
    sync = dict(first=0, last=450, offset=0)
    hidden, gap = list(snapshot_windows(frames, rnd, sync, 0))
    assert hidden["reason"] == "hidden_minimap"
    assert hidden["pts"] == 120 and not hidden["view_valid"]
    assert gap["pts"] is None and gap["reason"] == "missing_native_frame"
    rnd["events"].append(_snapshot(260, "p"))
    with pytest.raises(ValueError, match="Duplicate snapshot"):
        list(snapshot_windows(frames, rnd, sync, 0))


def test_bracket_at_first_pts_and_outside_video():
    frames = [dict(video_ms=t, view_valid=True, players=[]) for t in [500, 550, 850]]
    rnd = dict(
        freezetimeEndT=0, events=[_snapshot(t, "p") for t in (480, 500, 570, 860)]
    )
    before, exact, gap, after = snapshot_windows(
        frames, rnd, dict(first=0, last=900, offset=0), 0
    )
    assert exact["view_valid"] and exact["bracket_ms"] == (500, 550)
    assert before["reason"] == after["reason"] == "missing_native_bracket"
    assert gap["pts"] == 550 and gap["reason"] == "native_frame_gap"


def test_same_players_on_another_map_are_not_an_alignment(capture):
    with pytest.raises(ValueError, match="Unmatched"):
        align_banner_snapshots(
            *capture,
            baseline_receipt=_baseline(capture[1]),
            reference_map_id="41-m1",
            policy=ClockPolicy(),
            phase_latency_ms=300,
        )
