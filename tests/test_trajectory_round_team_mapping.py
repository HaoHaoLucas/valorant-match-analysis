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


def late_round():
    roster = [dict(player_uid=f'p{i}', team_uid=team, agent=agent)
              for i, team, agent in [(0, 'A', 'phoenix'), (1, 'A', 'viper'),
                                     (5, 'B', 'phoenix'), (6, 'B', 'omen')]]
    observations = [observation(t) for t in (500, 700, 900, 1900, 2900)]
    observations[1]['cut'] = True
    details = {500: dict(team_bindings=pair(500))}
    for row in observations[2:]:
        t = row['video_ms']
        details[t] = dict(fresh_named_colors=[
            dict(player_uid=r['player_uid'], team_uid=r['team_uid'], slot_index=i,
                 colour='red' if i < 5 else 'teal', round_uid='r',
                 observed_at_ms=t, identity_verified=True)
            for i, r in zip((0, 5, 6), [roster[0], *roster[2:]])])
    return observations, details, roster


def test_repeated_named_cards_resolve_only_an_abstained_mirror():
    from src.vod_enrichment.trajectory_compact_video import bind_with_hud
    obs, details, roster = late_round()
    report = build_round_mapping(obs, details, roster)
    detail = mapped_detail(obs[2], details[900], report)
    assert not detail['team_bindings']
    assert detail['mirror_mapping']['red']['evidence_ids'] == ['hud:r:900:0', 'hud:r:1900:0', 'hud:r:2900:0']
    pred = dict(identity_probabilities={'phoenix': .99, 'viper': .01}, readability_probability=.99)
    result = bind_with_hud(dict(pred), dict(label='red'), obs[2], detail, roster, None)
    assert result['player_uid'] == 'p0' and result['team_binding_evidence_ids']
    unique = dict(pred, identity_probabilities={'viper': .99, 'phoenix': .01})
    assert bind_with_hud(unique, dict(label='teal'), obs[2], detail, roster, None)['player_uid'] == 'p1'
    assert bind_with_hud(dict(pred, readability_probability=.01), dict(label='red'), obs[2], detail, roster, None)['player_uid'] is None
    assert 'mirror_mapping' not in mapped_detail(dict(obs[1], view_valid=False), detail, report)


@pytest.mark.parametrize('problem', ['cached_name', 'wrong_team', 'one_opponent', 'short_run',
                                     'long_cut', 'different_round', 'reordered_slot', 'previous_unresolved'])
def test_repeated_hud_requires_new_consistent_names_in_current_segment(problem):
    obs, details, roster = late_round()
    rows = details[1900]['fresh_named_colors']
    if problem == 'cached_name':
        rows[0]['observed_at_ms'] = 900
    elif problem == 'wrong_team':
        rows[1]['team_uid'] = 'A'
    elif problem == 'one_opponent':
        rows.pop()
    elif problem == 'short_run':
        obs.pop()
    elif problem == 'long_cut':
        obs[0]['video_ms'] = 0
        details[0] = dict(team_bindings=pair(0))
    elif problem == 'different_round':
        rows[0]['round_uid'] = 'previous'
    elif problem == 'reordered_slot':
        rows[0]['slot_index'] = 1
    else:
        details[500] = {}
    report = build_round_mapping(obs, details, roster)
    assert all('mirror_mapping' not in interval for interval in report['intervals'])
