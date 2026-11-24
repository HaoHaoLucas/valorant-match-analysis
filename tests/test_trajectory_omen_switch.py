import pytest

from src.vod_enrichment.trajectory_route_displacements import _extended_omen_switch


@pytest.mark.parametrize("case", ["both_sites", "unchanged_destination", "flash", "late_destination", "frame_gap"])
def test_named_omen_switch_with_missing_portrait_readings(case):
    times = list(range(0, 1001, 20))
    cut = 12
    scores = [[.95, .18] if i < cut else [.2, .47] for i in range(len(times))]
    for row in scores[cut + 11:]:
        row[1] = .91
    if case == "unchanged_destination":
        for row in scores[cut:]:
            row[1] = .19
    elif case == "flash":
        scores[cut + 1][0] = .94
    elif case == "late_destination":
        scores[cut][1] = .19
    elif case == "frame_gap":
        times = [t if i < cut else t+160 for i,t in enumerate(times)]
    assert _extended_omen_switch(times, cut, dict(native_switch_score_pairs=scores)) == (case == "both_sites")

@pytest.mark.parametrize("arrival_delta, accepted", [(.28, True), (.03, False)])
def test_find_checks_two_sites_before_accepting_long_gap(monkeypatch, arrival_delta, accepted):
    from src.vod_enrichment import trajectory_route_displacements as module
    times = list(range(0, 1801, 20))
    frames = []
    for t in times:
        p = dict(player_uid="u", life_state="alive", life_segment_id="one", position=None)
        if t in (100, 300, 1300, 1500, 1700):
            p.update(position=[10 if t <= 300 else 85, 30], position_source="observed",
                     identity_status="assigned", observation_ids=[str(t)])
        frames.append(dict(video_ms=t, round_uid="r", view_valid=True, players=[p]))
    monkeypatch.setattr(module, "_casts", lambda *_: [("u",[100,300,500,700],1,"from-the-shadows")])
    def switch(src, frames, lo, hi, *args):
        samples = [[.95,.12] if j < 18 else [.15,.12+arrival_delta] for j in range(hi-lo+1)]
        samples[-1][1] = .95
        return lo+18,dict(native_switch_score_pairs=samples)
    monkeypatch.setattr(module, "_native_change", switch)
    events = module.find(dict(roster=[dict(player_uid="u",name="U",agent="omen")],
                              frames=frames,asset_id="v"),{},[])
    assert bool(events) == accepted
    if events:
        assert events[0]["video_ms"] == 660
        assert events[0]["native_evidence"]["extended_bracket_ms"] == 1000
