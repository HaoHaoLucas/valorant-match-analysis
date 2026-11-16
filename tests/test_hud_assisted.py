from copy import deepcopy

import numpy as np
import pytest

from src.vod_enrichment import hud_assisted as assisted


def roster():
    return [{'player_uid': f'rib:{i}', 'rib_player_id': str(i), 'name': f'player{i}',
             'team_uid': f'team:{i//5}', 'team_name': f'Team{i//5}', 'agent': f'agent{i}',
             'roster_status': 'sources_agree'} for i in range(10)]


def frame():
    return {'layout_status': 'active_hud_candidate', 'slots': [
        {'screen_slot': i, 'screen_side': 'left' if i < 5 else 'right',
         'name': {'value': f'player{i}'}, 'agent': {'value': f'agent{i}'}} for i in range(10)]}


def game(map_name, number):
    tables = []
    for team in range(2):
        rows = ''.join(f'<div class="ovw-row"><a href="/player/{i}/player{i}"><div class="ovw-player-name">player{i}</div></a><div class="mod-agents"><img alt="agent{i}"></div></div>' for i in range(team*5, team*5+5))
        tables.append(f'<div class="ovw-table">{rows}</div>')
    return f'<div class="vm-stats-game" data-game-id="{number}"><div class="vm-stats-game-header"><div class="team-name">Team0</div><div class="score">13</div><div class="map-name">{map_name} <span>PICK</span></div><div class="team-name">Team1</div><div class="score">8</div></div>{"".join(tables)}</div>'


def test_vlr_selects_specific_map_not_all_maps_or_current_roster():
    html = '<div class="vm-stats-game" data-game-id="all">Wrong current roster</div>' + game('Split', 10) + game('Haven', 11)
    value = assisted.parse_vlr(html, 2, 'haven')
    assert value['vlr_game_id'] == '11' and len(value['roster']) == 10
    assert value['roster'][0]['team_name'] == 'Team0' and value['roster'][5]['team_name'] == 'Team1'
    with pytest.raises(ValueError, match='map mismatch'):
        assisted.parse_vlr(html, 2, 'split')


def test_vlr_incomplete_or_challenge_page_is_rejected():
    with pytest.raises(ValueError, match='missing'):
        assisted.parse_vlr('<html>Please enable JavaScript</html>', 1, 'split')
    with pytest.raises(ValueError, match='five players'):
        assisted.parse_vlr(game('Split', 1).replace('ovw-player-name', 'unknown', 1), 1, 'split')


def test_roster_checks_score_and_reports_agent_conflict():
    vlr = assisted.parse_vlr(game('Split', 1), 1, 'split')
    catalog = {'teams': ['Team0', 'Team1'], 'map_number': 1, 'series_id': 100}
    replay = {'map': 'split', 'rounds': [{'winner': 'A'}]*13 + [{'winner': 'B'}]*8,
              'roster': {str(i): {'name': f'player{i}', 'team': 'A' if i < 5 else 'B'} for i in range(10)},
              'agents': {str(i): f'agent{i}' for i in range(10)}}
    result = assisted.reconcile_roster(catalog, replay, vlr)
    assert all(p['roster_status'] == 'sources_agree' for p in result)
    replay['agents']['0'] = 'conflicting-agent'
    result = assisted.reconcile_roster(catalog, replay, vlr)
    assert result[0]['agent'] is None and result[0]['roster_status'] == 'source_conflict'
    vlr['scores'][0] = 12
    with pytest.raises(ValueError, match='score differs'):
        assisted.reconcile_roster(catalog, replay, vlr)


def test_explicit_alias_and_team_agent_corroborated_ocr_typo():
    row, players = frame(), roster()
    row['slots'][0]['name']['value'] = 'nickname'
    row['slots'][1]['name']['value'] = 'p1ayer1'
    bindings = assisted.bind_slots(row, players, {'nickname': {'canonical': 'player0', 'evidence': 'source-frame'}})
    assert bindings[0]['player']['player_uid'] == 'rib:0'
    assert bindings[0]['method'] == 'documented_alias'
    assert bindings[1]['player']['player_uid'] == 'rib:1'
    assert bindings[1]['method'] == 'ocr_typo_team_agent_agree'
    row['slots'][1]['agent']['value'] = None
    assert assisted.bind_slots(row, players, {})[1]['player'] is None


def test_duplicate_identity_and_unreadable_layout_do_not_fill_players():
    row = frame()
    row['slots'][1]['name']['value'] = 'player0'
    value = assisted.bind_slots(row, roster(), {})
    assert value[0]['player'] is None and value[1]['player'] is None
    row = frame()
    row['layout_status'] = 'layout_unverified'
    # Layout invalidity must block fuzzy matching as well as exact matching.
    assert all(v['player'] is None for v in assisted.bind_slots(row, roster(), {}))


def test_team_swap_preserves_player_ids():
    row = frame()
    for i, slot in enumerate(row['slots']):
        actual = (i+5)%10
        slot['name']['value'], slot['agent']['value'] = f'player{actual}', f'agent{actual}'
    result = assisted.bind_slots(row, roster(), {})
    assert [x['player']['player_uid'] for x in result] == [f'rib:{(i+5)%10}' for i in range(10)]


def test_life_transition_inside_clock_error_window_is_unknown():
    rnd = {'freezetimeEndT': 100, 'playerStates': {'1': [{'t': 0, 'alive': True}, {'t': 1100, 'alive': False}]}, 'events': []}
    assert assisted.life_at_window(rnd, '1', {'start_ms': 500, 'end_ms': 1500})['value'] == 'unknown'
    assert assisted.life_at_window(rnd, '1', {'start_ms': 1500, 'end_ms': 1800})['value'] == 'dead'
    assert assisted.life_at_window(rnd, '1', None)['value'] == 'unknown'
    rnd['playerStates']['1'].append({'t': 2100, 'alive': True})
    assert assisted.life_at_window(rnd, '1', {'start_ms': 2500, 'end_ms': 3000})['value'] == 'alive'


def test_event_mapping_is_candidate_and_excludes_pause():
    config = {'rounds': [{'round_num': 2, 'alignment_status': 'coarse_index_only', 'segments': [
        {'kind': 'live', 'video_start_ms': 10000, 'video_end_ms': 20000, 'action_start_ms': 0, 'action_end_ms': 10000, 'error_ms': 1500}]}]}
    value = assisted.event_video_window(5000, config, 2)
    assert value['center_video_ms'] == 15000 and value['start_video_ms'] == 13500
    assert value['video_verified'] is False
    config['rounds'][0]['segments'][0]['kind'] = 'pause'
    assert assisted.event_video_window(5000, config, 2) is None


def test_ring_conflict_keeps_raw_and_abstains(monkeypatch):
    raw = {'screen_slot': 0, 'card_status': 'active_bar_candidate', 'ultimate': {'points': 2, 'ready': False}}
    binding = {'player': roster()[0]}
    config = {'calibration_video_ms': 100, 'slots': [{'player_id': '0', 'required': 9, 'calibration_score': .8}]}
    monkeypatch.setattr(assisted.rings, 'read_ring', lambda *a, **k: {'points': 3, 'ready': False})
    value = assisted.merge_ultimate(raw, binding, config, np.zeros((10, 10, 3)))
    assert value['points'] is None and value['required'] == 9 and value['status'] == 'conflict'
    assert value['ring_observation']['points'] == 3 and raw['ultimate']['points'] == 2


def test_full_ring_uses_map_calibration_not_upstream_seven():
    raw = {'screen_slot': 1, 'card_status': 'active_bar_candidate', 'ultimate': {'points': None, 'ready': True}}
    config = {'calibration_video_ms': 100, 'slots': [{'player_id': '0', 'required': 9, 'calibration_score': .8}]}
    result = assisted.merge_ultimate(raw, {'player': roster()[0]}, config, np.zeros((10, 10, 3)))
    assert result['points'] == 9 and result['required'] == 9


def test_cast_position_never_becomes_effect_position():
    rnd = {'roundNum': 2, 'freezetimeEndT': 100, 'events': [{'type': 'ability', 't': 200, 'actorId': 1, 'ability': 'dark-cover', 'pos': {'x': 1, 'y': 2}}]}
    value = assisted.round_events('270-m1', rnd)[0]
    assert value['cast_pos_rib'] == {'x': 1, 'y': 2} and value['effect_position'] is None
    assert value['source'] == 'rib' and value['video_verified'] is False


def test_contract_cannot_be_relabeled_independent():
    with pytest.raises(ValueError, match='assisted input'):
        assisted.validate_input({'version': 'post-match-assisted-input-1', 'mode': 'video_only', 'independent_reference': True})


def correction_case():
    doc = assisted.validate_corrections(assisted.read(assisted.CORRECTIONS))
    c = doc['corrections'][0]
    row = {k: c[k] for k in ('map_id', 'round_num', 'asset_id', 'video_ms')}
    row.update(id='test-frame', frame_path='frame.png', evidence_files={'frame.png': c['frame_sha256']})
    return doc, row, {'player_uid': c['player_uid']}


def test_reviewed_life_correction_retains_rib_and_other_conflicts():
    doc, row, player = correction_case()
    rib = {'value': 'dead', 'source': 'rib'}
    original = {'value': 'unknown', 'source': 'rib'}
    reasons = ['rib_dead_hud_active_conflict', 'other_field_conflict']
    value, unresolved, resolution = assisted.apply_life_correction(row, player, rib, original, reasons, doc)
    assert value['value'] == 'alive' and value['source'] == 'user_reviewed_video'
    assert unresolved == ['other_field_conflict']
    assert resolution['rib_original'] == rib and resolution['previous_merged'] == original
    assert resolution['independent_reference'] is False
    assert len(reasons) == 2 and original['value'] == 'unknown'  # no mutation


@pytest.mark.parametrize('field,value', [('video_ms', 4368347.28), ('round_num', 18),
                                         ('asset_id', 'another-video'), ('map_id', '270-m1')])
def test_correction_does_not_spread_to_other_frames_rounds_or_sources(field, value):
    doc, row, player = correction_case()
    row[field] = value
    assert assisted.apply_life_correction(row, player, {'value': 'dead'}, {'value': 'unknown'}, [], doc)[2] is None


def test_correction_rejects_stale_evidence_state_and_duplicate_scope():
    doc, row, player = correction_case()
    assert assisted.apply_life_correction(row, {'player_uid': 'rib:other'}, {'value': 'dead'}, {}, [], doc)[2] is None
    assert assisted.apply_life_correction(row, None, {'value': 'dead'}, {}, [], doc)[2] is None
    with pytest.raises(ValueError, match='RIB state changed'):
        assisted.apply_life_correction(row, player, {'value': 'alive'}, {}, [], doc)
    row['evidence_files']['frame.png'] = '0' * 64
    with pytest.raises(ValueError, match='evidence changed'):
        assisted.apply_life_correction(row, player, {'value': 'dead'}, {}, [], doc)
    duplicate = deepcopy(doc)
    duplicate['corrections'].append({**duplicate['corrections'][0], 'id': 'other-id'})
    with pytest.raises(ValueError, match='Duplicate'):
        assisted.validate_corrections(duplicate)
