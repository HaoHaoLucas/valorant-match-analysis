import copy
import pytest
from src.vod_enrichment.trajectory_round_team_mapping import build_round_mapping, mapped_detail

ROSTER = [dict(team_uid='A'), dict(team_uid='B')]


def observation(t, **extra):
    return dict(video_ms=t, round_uid='r', view_valid=True, **extra)


def pair(t, red='A', teal='B'):
    return {c: dict(team_uid=u, start_ms=t, evidence=[
        dict(identity_verified=True, slot_index=i) for i in slots])
        for c, u, slots in [('red', red, [0, 1]), ('teal', teal, [5, 6])]}


def test_offline_backward_fill_retains_real_anchor_time_and_deduplicates_cache():
    obs = [observation(t) for t in [0, 200, 400]]
    details = {0: {}, 200: dict(team_bindings=pair(200)), 400: dict(team_bindings=pair(200))}
    before = copy.deepcopy(details)
    report = build_round_mapping(obs, details, ROSTER)
    team = mapped_detail(obs[0], details[0], report)['team_bindings']['red']
    assert team['team_uid'] == 'A' and team['start_ms'] == 200
    assert team['evidence_ids'] == ['hud:r:200:0', 'hud:r:200:1']
    assert report['intervals'][0]['distinct_anchor_counts'] == dict(red=1, teal=1)
    assert details == before


def test_conflict_quarantines_segment_and_next_round_initializes_independently():
    details = {0: dict(team_bindings=pair(0)), 200: dict(team_bindings=pair(200, 'B', 'A'))}
    report = build_round_mapping([observation(0), observation(200)], details, ROSTER)
    assert report['intervals'][0]['status'] == 'conflicting_named_hud'
    assert not mapped_detail(observation(0), details[0], report)['team_bindings']
    report = build_round_mapping([dict(observation(200), round_uid='r2')], {200: details[200]}, ROSTER)
    assert report['intervals'][0]['mapping']['red']['team_uid'] == 'B'
    with pytest.raises(ValueError, match='separately'):
        build_round_mapping([observation(0), dict(observation(200), round_uid='r2')], details, ROSTER)


def test_invalid_view_and_cut_block_cached_anchor_reuse():
    for extra in [dict(view_valid=False), dict(cut=True)]:
        obs = [observation(0), dict(observation(200), **extra), observation(400)]
        details = {0: dict(team_bindings=pair(0)), 200: {}, 400: dict(team_bindings=pair(0))}
        report = build_round_mapping(obs, details, ROSTER)
        assert len(report['intervals']) == 2
        assert report['intervals'][1]['status'] == 'insufficient_paired_named_hud'
        assert not report['intervals'][1]['mapping']


def test_one_slot_unverified_or_single_color_is_not_propagated():
    for change in ['one_slot', 'unverified', 'single_color']:
        teams = pair(200)
        if change == 'one_slot':
            teams['red']['evidence'].pop()
        elif change == 'unverified':
            teams['red']['evidence'][0]['identity_verified'] = False
        else:
            teams.pop('red')
        details = {0: {}, 200: dict(team_bindings=teams)}
        report = build_round_mapping([observation(0), observation(200)], details, ROSTER)
        assert not mapped_detail(observation(0), {}, report)['team_bindings']


def test_old_cache_does_not_quarantine_a_new_named_pair_after_a_cut():
    observations = [observation(0), observation(200, cut=True), observation(400), observation(600)]
    details = {0: dict(team_bindings=pair(0)), 400: dict(team_bindings=pair(0)),
               600: dict(team_bindings=pair(600, 'B', 'A'))}
    mapping = build_round_mapping(observations, details, ROSTER)
    assert mapped_detail(observations[-1], details[600], mapping)['team_bindings']['red']['team_uid'] == 'B'


def test_recheck_upgrades_a_sparse_team_binding_at_its_actual_timestamp():
    from src.vod_enrichment.team_binding import TeamBindings
    cache = TeamBindings(recheck_ms=2000)
    details = {}
    for t in (0, 200, 400):
        readings = [dict(colour=color, team_uid=item['team_uid'], **row) for color, item in pair(t).items()
                    for row in (item['evidence'] if t else item['evidence'][:1])]
        details[t] = dict(team_bindings=cache.observe(t, readings, layout='live'))
    report = build_round_mapping([observation(t) for t in details], details, ROSTER)
    assert report['intervals'][0]['mapping']['red']['start_ms'] == 200
    assert len(details[0]['team_bindings']['red']['evidence']) == 1
