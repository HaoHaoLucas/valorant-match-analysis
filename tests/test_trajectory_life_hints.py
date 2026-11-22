import pytest
from src.vod_enrichment.trajectory_life_hints import frame_hint


def fixture():
    item = dict(id='m-frame-010', map_id='m', round_num=13, asset_id='a', video_ms=123,
                kind='frame', review_group='assisted', image_sha256='hash')
    roster = [dict(name=f'p{i}', agent=f'a{i}') for i in range(10)]
    # HUD order reverses the stable roster: screen index must never index life_states.
    slots = [dict(screen_slot=i, screen_side='left' if i < 5 else 'right',
                  name=f'p{9-i}', agent=f'a{9-i}', player_uid=f'rib:{9-i}',
                  life=dict(value='alive' if i % 2 else 'dead', source='rib'), conflicts=[])
             for i in range(10)]
    return item, {**item, 'slots': slots}, roster


def test_screen_order_maps_to_stable_roster_and_conflicts_abstain():
    item, frame, roster = fixture()
    roster[9]['agent'] = 'kay/o'
    frame['slots'][0]['agent'] = 'kayo'
    frame['slots'][1]['conflicts'] = ['rib_dead_hud_active_conflict']
    frame['slots'][2]['name'] = None
    hint = frame_hint(item, frame, roster)
    assert hint['slots'][0]['player_slot'] == 10
    assert hint['slots'][0]['value'] == 'dead'
    assert hint['slots'][1]['value'] == 'unknown'
    assert hint['slots'][2]['player_slot'] is None
    assert hint['slots'][2]['value'] == 'unknown'
    assert hint['auto_verified'] is False


@pytest.mark.parametrize('field,value', [('video_ms', 125), ('asset_id', 'other'), ('round_num', 2)])
def test_wrong_frame_rejected(field, value):
    item, frame, roster = fixture()
    frame[field] = value
    with pytest.raises(ValueError):
        frame_hint(item, frame, roster)


def test_blind_and_duplicate_identity():
    item, frame, roster = fixture()
    item['review_group'] = 'blind'
    with pytest.raises(ValueError):
        frame_hint(item, frame, roster)
    item['review_group'] = 'assisted'
    frame['slots'][1].update({k: frame['slots'][0][k] for k in ('name', 'agent', 'player_uid')})
    hint = frame_hint(item, frame, roster)
    assert all(s['player_slot'] is None and s['value'] == 'unknown' for s in hint['slots'][:2])
