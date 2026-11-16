import copy

import pytest

from src.vod_enrichment import omen_instances as m


@pytest.fixture
def packet(monkeypatch):
    monkeypatch.setattr(m, 'rib_to_plot', lambda x, y, *args: [x, y])
    casts = [{'id': 'cast1', 'player_id': 'one', 'ability_id': 'dark-cover', 'action_ms': 0}]
    data = {'map_id': '270-m1', 'round_num': 1, 'generation': 'g', 'revision': 0,
            'casts': casts, 'geometry': {'bounds': {}, 'map_name': 'test'},
            'ability_observations': [{'cast_id': 'cast1', 'cast_pos_rib': {'x': 0, 'y': 0}}],
            'smoke_position_candidates': [], 'alignment': []}
    cfg = {'minimap': {'homography': [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}}
    model = {'speed_px_s': {'min': 80, 'median': 100, 'max': 125}, 'expansion_ms': 1500, 'duration_ms': 15000}
    return data, cfg, model


def point(name, start=2500, end=4000, xy=(100, 0), casts=('cast1',), status='inferred', marker=False, manual=False):
    return {'id': name, 'kind': 'point', 'landing_status': 'body_supported',
        'position_basis': 'smoke_body', 'quality': {'status': 'candidate', 'score': .8,
        'method': 'manual' if manual else 'observed'},
        'association': {'status': status, 'candidate_cast_ids': list(casts)},
        'samples': [{'point': list(xy), 'action_ms': t, 'video_ms': t+10000} for t in (start, end)],
        'legacy_ids': ['smoke-position-marker'] if marker else [], 'evidence': []}


def run(packet, *points):
    data, cfg, model = packet
    data['smoke_position_candidates'] = list(points)
    return m.derive(data, cfg, model)['rows']


def test_fragments_give_one_cast_one_position_and_natural_expiry(packet):
    rows = run(packet, point('a'), point('b', start=5000, end=7000))
    assert len(rows) == 1
    assert rows[0]['observation_ids'] == ['a', 'b']
    assert rows[0]['estimate']['start_ms'] == 2500
    assert rows[0]['estimate']['end_ms'] == 17500
    assert rows[0]['confidence'] == 'low'


def test_raw_observations_and_unknown_intervals_are_not_rewritten(packet):
    original = point('a'); saved = copy.deepcopy(original)
    run(packet, original)
    assert original == saved
    assert 'active_intervals' not in original


def test_video_clock_offset_not_added_to_action_formula(packet):
    p = point('a', marker=True)
    initial = run(packet, p)[0]['estimate']
    for s in p['samples']:
        s['video_ms'] += 50000
        s['alignment_error_ms'] = 1500
    assert run(packet, p)[0]['estimate'] == initial


def test_no_position_is_never_replaced_by_caster_location(packet):
    row = run(packet)[0]
    assert row['status'] == 'missing_position'
    assert row['center_plot_percent'] is None and row['estimate'] is None


def test_missing_parameters_keeps_location(packet):
    packet[2]['speed_px_s'] = None
    row = run(packet, point('a'))[0]
    assert row['status'] == 'located' and row['estimate'] is None


@pytest.mark.parametrize('speed,delay', [({'median': 100}, 1500),
    ({'min': 0, 'median': 100, 'max': 125}, 1500),
    ({'min': 80, 'median': float('nan'), 'max': 125}, 1500),
    ({'min': 80, 'median': 100, 'max': 125}, -1)])
def test_invalid_parameters_do_not_erase_destination_or_crash(packet, speed, delay):
    packet[2].update(speed_px_s=speed, expansion_ms=delay)
    assert run(packet, point('a'))[0]['status'] == 'located'


def test_parameter_change_recalculates_without_video_decoding(packet):
    before = run(packet, point('a'))[0]['estimate']
    packet[2]['expansion_ms'] = 2000
    after = run(packet, point('a'))[0]['estimate']
    assert after['start_ms'] == before['start_ms'] + 500
    assert after['parameter_digest'] != before['parameter_digest']


def test_alignment_change_rejects_stale_points(packet):
    p = point('a'); p['alignment_version'] = m.digest([])
    assert run(packet, p)[0]['estimate']
    packet[0]['alignment'] = [{'kind': 'nonlive'}]
    assert run(packet, p)[0]['status'] == 'missing_position'


def test_unique_release_cannot_be_reused_by_two_casts(packet):
    packet[0]['casts'].append({'id': 'cast2', 'player_id': 'two', 'ability_id': 'dark-cover', 'action_ms': 100})
    rows = run(packet, point('a', casts=('cast1', 'cast2'), status='ambiguous', marker=True))
    assert sum(r['center_plot_percent'] is not None for r in rows) == 1
    selected = next(r for r in rows if r['center_plot_percent'])
    assert selected['confidence'] == 'low'
    assert selected['association_alternatives']


def test_repeated_cast_at_same_position_stays_two_instances(packet):
    packet[0]['casts'].append({'id': 'cast2', 'player_id': 'one', 'ability_id': 'dark-cover', 'action_ms': 5000})
    packet[0]['ability_observations'].append({'cast_id': 'cast2', 'cast_pos_rib': {'x': 0, 'y': 0}})
    a = point('a', marker=True); a['appearance'] = {'present': True}
    b = point('b', start=7500, end=9000, casts=('cast2',), marker=True); b['appearance'] = {'present': True}
    rows = run(packet, a, b)
    assert [r['observation_ids'] for r in rows] == [['a'], ['b']]
    assert rows[1]['estimate']['start_ms'] == 7500


def test_reviewed_owner_rejects_incompatible_cast_and_manual_point_wins(packet):
    row = run(packet, point('auto', xy=(90, 0)), point('manual', xy=(100, 0), status='reviewed', manual=True))[0]
    assert row['center_plot_percent'] == [100, 0]
    assert row['confidence'] == 'reviewed'
    row = run(packet, point('other', casts=('other',), status='reviewed'))[0]
    assert row['center_plot_percent'] is None


def test_manual_position_without_reviewed_owner_is_used_but_stays_low(packet):
    row = run(packet, point('auto', xy=(90, 0)), point('manual', xy=(100, 0), status='ambiguous', manual=True))[0]
    assert row['center_plot_percent'] == [100, 0]
    assert row['estimate']['travel_ms'] == 1000
    assert row['confidence'] == 'low'
    assert row['reason'] == 'manual_position_only'


def test_known_other_ability_not_reassigned_to_omen(packet):
    p = point('viper'); p['compatible_ability_ids'] = ['poison-cloud']
    assert run(packet, p)[0]['center_plot_percent'] is None


def test_old_automatic_owner_cannot_exclude_compatible_round_cast(packet):
    packet[0]['casts'].append({'id': 'old', 'player_id': 'two', 'ability_id': 'dark-cover', 'action_ms': -100000})
    rows = run(packet, point('a', casts=('old',)))
    assert rows[0]['center_plot_percent'] == [100, 0]
    assert rows[0]['confidence'] == 'low'
    assert rows[1]['center_plot_percent'] is None


def test_overlapping_distinct_centres_are_not_averaged(packet):
    row = run(packet, point('a', xy=(90, 0)), point('b', xy=(100, 0)))[0]
    assert row['center_plot_percent'] in ([90, 0], [100, 0])
    assert len(row['alternatives']) == 1


def test_changed_geometry_and_revision_recalculate_immediately(packet):
    first = run(packet, point('a'))[0]
    packet[0]['revision'] = 1
    second = run(packet, point('a', xy=(50, 0)))[0]
    assert first['estimate']['travel_ms'] == 1000
    assert second['estimate']['travel_ms'] == 500
    assert second['revision'] == 1


def test_no_omen_and_holdout_return_no_predictions(packet):
    packet[0]['casts'] = []
    assert run(packet) == []
    packet[0]['map_id'] = '272-m1'
    assert m.derive(*packet)['status'] == 'not_processed'
