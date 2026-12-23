"""Clock diagnostics cannot manufacture a new snapshot interval."""

from copy import deepcopy

import pytest

from .clock_evidence import adjust, plant_edges, repeated_banner_window


def test_two_independent_indicators_bracket_a_plant():
    pts = list(range(0, 1000, 33))
    yellow = [11] * 12 + [0, 3, 4] + [0] * 16
    digits = [450] * 13 + [0] * 18
    edge = plant_edges(pts, yellow, digits)
    assert edge["event_ms"] == 396
    assert edge["reason"] == "corroborated"
    digits = [450] * 17 + [0] * 14
    assert plant_edges(pts, yellow, digits)["event_ms"] is None
    assert plant_edges(pts, yellow, [450] * 31) is None
    assert plant_edges(pts, yellow[:16] + [12] + yellow[17:], digits) is None
    assert plant_edges(pts[:10] + [480] + pts[11:], yellow, digits) is None
    with pytest.raises(ValueError):
        plant_edges(pts[:-1], yellow, digits)


def repeated():
    deaths = [2000, 4000, 6000, 8000]
    roster = [dict(player_uid=f"m-{i}") for i in range(4)]
    rnd = dict(
        freezetimeEndT=1000,
        events=[dict(t=t, type="kill", targetId=str(i)) for i, t in enumerate(deaths)],
    )
    frames = [
        dict(video_ms=t, round_uid="r", view_valid=True) for t in range(0, 11000, 50)
    ]
    observations = []
    for f in frames:
        dets = [dict(detector_score=1, visual_identity_scores={})]
        for i, t in enumerate(deaths):
            if f["video_ms"] < t + 1000:
                dets.append(
                    dict(detector_score=0.9, visual_identity_scores={f"m-{i}": 0.99})
                )
        observations.append(dict(f, detections=dets))
    raw = dict(
        provenance=dict(matched_replay_positions_used=False),
        roster=roster,
        frames=frames,
        observations=observations,
    )
    feed = dict(
        round_uid="r",
        events=[
            dict(
                player_uid=f"m-{i}",
                video_ms=t + 1200 + delay,
                source="named_opponent_killfeed",
            )
            for delay in (0, 900)
            for i, t in enumerate(deaths)
        ],
    )
    return raw, feed, rnd


def test_residual_identity_loss_rejects_lingering_banners():
    raw, feed, rnd = repeated()
    window = repeated_banner_window(raw, feed, rnd)
    assert window.offset_ms == 975
    assert window.video_ms(2000) == 2975
    assert window.video_ms(1999) is None
    assert window.video_ms(8001) is None
    receipt = dict(
        calibrated_timing=dict(shift_ms=0, reason="unresolved"),
        timing=dict(baseline=None),
    )
    saved = deepcopy(receipt)
    out = adjust(raw, feed, rnd, receipt)
    assert out["reason"] == "event_only" and out["shift_ms"] == 0
    assert receipt == saved
    receipt["timing"]["baseline"] = {"offset": 90}
    assert adjust(raw, feed, rnd, receipt) == receipt["calibrated_timing"]


def test_reject_wrong_identity_time_and_cuts():
    raw, feed, rnd = repeated()
    for wrong in (
        dict(rnd, events=rnd["events"] + [rnd["events"][0]]),
        dict(rnd, events=rnd["events"][:-1]),
    ):
        assert repeated_banner_window(raw, feed, wrong) is None
    assert (
        repeated_banner_window(raw, dict(feed, events=feed["events"][:4]), rnd) is None
    )
    raw["frames"][88]["cut"] = True
    assert repeated_banner_window(raw, feed, rnd) is None
    raw["frames"][88]["cut"] = False
    feed["events"][0]["video_ms"] += 500
    assert repeated_banner_window(raw, feed, rnd) is None


def test_no_event_without_independent_witnesses():
    raw, feed, rnd = repeated()
    for tick in raw["observations"]:
        tick["detections"] = []
    assert repeated_banner_window(raw, feed, rnd) is None
    raw["observations"][3]["round_uid"] = "other"
    with pytest.raises(ValueError):
        repeated_banner_window(raw, feed, rnd)
