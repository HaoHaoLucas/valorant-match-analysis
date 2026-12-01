from src.vod_enrichment.trajectory_spike_carrier import apply_regions


def frame(time, *, alive=True, replay=False, a_position=None, segment="life-a"):
    return dict(round_uid="r", video_ms=time, view_valid=True,
                validity=dict(broadcast_replay=replay),
                players=[
                    dict(player_uid="a", life_state="alive" if alive else "dead",
                         life_segment_id=segment, position=a_position),
                    dict(player_uid="b", life_state="alive", position=None),
                ])


def cue(uid, time):
    return dict(player_uid=uid, video_ms=time, center=[35, 45], radius_percent=4,
                evidence_ids=[f"hud:{time}:{uid}", f"map:{time}"])


def test_carrier_regions_require_consistent_named_cues_and_are_never_points():
    frames = [
        frame(0), frame(100), frame(200), frame(300), frame(400),
        frame(500, replay=True), frame(600), frame(700, alive=False),
        frame(800, a_position=[35, 45]), frame(900, a_position=[36, 45]),
        frame(1000, segment="life-b"), frame(1100, segment="life-b"),
    ]
    samples = {t: cue("a", t) for t in (0, 100, 300, 500, 600, 700, 800, 900, 1000, 1100)}
    samples[200] = None  # Map symbol alone after losing the named handoff is insufficient.
    samples[400] = cue("b", 400)
    assert apply_regions({"frames": frames}, samples) == 2
    assert [f["video_ms"] for f in frames if "position_region" in f["players"][0]] == [100, 1100]
    assert frames[1]["players"][0]["position"] is None
    assert frames[1]["players"][0]["position_region"]["support_ids"] == samples[0]["evidence_ids"]
    assert frames[9]["players"][0]["position"] == [36, 45]
    assert all("position_region" not in f["players"][1] for f in frames)
