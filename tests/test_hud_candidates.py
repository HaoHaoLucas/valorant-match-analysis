"""Unknown handling, dependency pinning and isolated HUD candidate contracts."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import cv2
import pytest

from src.vod_enrichment import hud_candidates as hud
from src.vod_enrichment import valoscribe_backend as backend


def test_bar_gate_preserves_low_health_and_mirrored_cards_but_not_scene_colors():
    card = np.zeros((90, 320, 3), dtype=np.uint8)
    card[38:44, 60:65] = (190, 220, 0)  # Very short cyan bar.
    cv2.putText(card, '2', (275, 27), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1)
    assert hud.health_bar_evidence(card, 'left', True)['active_candidate']
    assert hud.health_bar_evidence(cv2.flip(card, 1), 'right', True)['active_candidate']
    assert not hud.health_bar_evidence(card, 'left', False)['active_candidate']
    no_digits = card.copy()
    no_digits[10:30, 265:308] = 0
    assert not hud.health_bar_evidence(no_digits, 'left', True)['active_candidate']
    background = card.copy()
    background[30:50, 60:310] = (190, 220, 0)
    assert not hud.health_bar_evidence(background, 'left', True)['active_candidate']
    warm = card.copy()
    warm[38:44, 60:310] = (20, 120, 220)
    assert not hud.health_bar_evidence(warm, 'left', True)['active_candidate']
    shifted = card.copy()
    shifted[38:44, 60:65] = 0
    shifted[38:44, 150:200] = (190, 220, 0)
    assert not hud.health_bar_evidence(shifted, 'left', True)['active_candidate']
    assert not hud.health_bar_evidence(card[:20], 'left', True)['active_candidate']


def test_development_evidence_dead_card_low_hp_and_real_source_disagreement():
    root = Path('exports/vod_enrichment/trajectory/hud-candidates/d53a56a81015e1b87665/images')
    if not root.exists():
        pytest.skip('Optional local development images absent')
    cases = [('274-m2-frame-000-slot-5.png', 'right', False),  # Darker: translucent dead card
             ('270-m1-frame-004-slot-6.png', 'right', True),  # OXY: visible 13 HP
             ('274-m2-frame-002-slot-3.png', 'left', True)]   # Asuna: conflict must remain
    for file, side, active in cases:
        evidence = hud.health_bar_evidence(cv2.imread(str(root / file)), side, True)
        assert evidence['active_candidate'] is active
        assert evidence['confidence'] is None


def test_full_ring_does_not_invent_seven_points():
    raw = {'charges': 7, 'is_full': True, 'white_pixel_ratio': .8}
    value = hud.ultimate_candidate(raw, True)
    assert value['points'] is None and value['required'] is None
    assert value['ready'] is True and value['active'] is None
    assert value['raw'] == raw and value['confidence'] is None


@pytest.mark.parametrize('raw,visible', [({'charges': 0, 'is_full': False}, True),
                                      ({'charges': 4, 'is_full': False}, False),
                                      ({'error': 'ValidationError'}, True), (None, True)])
def test_zero_missing_dead_or_invalid_ring_is_not_a_zero_observation(raw, visible):
    value = hud.ultimate_candidate(raw, visible)
    assert value['points'] is None and value['ready'] is None


def test_partial_ring_count_retains_unknown_denominator():
    value = hud.ultimate_candidate({'charges': 6, 'is_full': False}, True)
    assert value['points'] == 6 and value['required'] is None and value['confidence'] is None


@pytest.mark.parametrize('scores', [{'omen': .6}, {'omen': .9, 'viper': .89}, {}])
def test_agent_low_score_or_small_margin_abstains(scores):
    assert hud.agent_candidate(scores)['value'] is None


def test_agent_reports_ranking_not_probability():
    value = hud.agent_candidate({'omen': .95, 'viper': .4})
    assert value['value'] == 'omen' and value['confidence'] is None


def test_ocr_collage_keeps_rows_and_rejects_crossing_or_duplicate_text():
    def box(y0, y1):
        return [[0, y0], [100, y0], [100, y1], [0, y1]]
    values = hud.name_observations({'rec_texts': ['Cryo', 'bang', 'other', 'cross', 'weak'],
                                   'rec_scores': [.99, .99, .99, .99, .4],
                                   'rec_polys': [box(20, 80), box(170, 210), box(220, 240), box(280, 320), box(460, 480)]})
    assert values[0]['value'] == 'Cryo'
    assert all(values[i]['value'] is None for i in (1, 2, 3))
    assert len(values[1]['raw']) == 2


def test_selection_keeps_original_order_and_train_dev_separate():
    rows = [{'id': f'{mid}-{i}', 'map_id': mid, 'split': split, 'kind': 'frame'}
            for mid, split in [('270-m1', 'train'), ('274-m2', 'dev')] for i in range(4)]
    assert [r['id'] for r in hud.select_rows({'rows': rows}, 'both', 2)] == ['270-m1-0', '270-m1-1', '274-m2-0', '274-m2-1']
    assert all(r['split'] == 'dev' for r in hud.select_rows({'rows': rows}, 'dev', 3))
    rows.append({'id': 'bad', 'map_id': '272-m1', 'split': 'dev', 'kind': 'frame'})
    with pytest.raises(ValueError, match='Holdout'):
        hud.select_rows({'rows': rows}, 'both', 2)


def test_layout_rejects_out_of_bounds_and_mirrors_card_coordinates():
    config = hud.read(hud.CONFIG)
    hud.validate_layout(config)
    left, right = hud.card_rect(config, 0), hud.card_rect(config, 5)
    assert left[0] + right[0] + left[2] == 1920 and left[1:] == right[1:]
    bad = deepcopy(config)
    bad['regions']['individual_player_info']['ultimate']['width'] = 1000
    with pytest.raises(ValueError, match='outside card'):
        hud.validate_layout(bad)


def test_pinned_dependency_detects_modified_source(tmp_path, monkeypatch):
    data = b'original source'
    path = tmp_path / 'source.py'
    path.write_bytes(data)
    monkeypatch.setattr(backend, 'lock_data', lambda: {'files': [{'path': 'source.py', 'sha': backend.blob_sha(data)}]})
    assert backend.verify(tmp_path) == tmp_path.resolve()
    path.write_bytes(b'modified source')
    with pytest.raises(ValueError, match='modified'):
        backend.verify(tmp_path)


def test_actual_backend_rejects_blank_and_other_resolution_without_roster_lookup(monkeypatch):
    dependency = backend.DEFAULT_CACHE / backend.lock_data()['commit']
    if not dependency.exists():
        pytest.skip('Optional pinned dependency not fetched')
    reader = hud.HudReader(dependency, hud.CONFIG)
    original = Path.open
    def guarded(path, *args, **kwargs):
        if any(word in str(path).replace('\\', '/').lower() for word in ('vct_2026', 'replay', 'assets.json', '/configs/')):
            raise AssertionError(f'Unexpected metadata read: {path}')
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'open', guarded)
    row = reader.read(np.zeros((1080, 1920, 3), dtype=np.uint8))
    assert row['layout_status'] == 'layout_unverified' and len(row['slots']) == 10
    for slot in row['slots']:
        assert slot['name']['value'] is None and slot['agent']['value'] is None
        assert slot['ultimate']['points'] is None and slot['life_state'] == 'unknown'
        assert slot['player_uid'] is None and slot['team_uid'] is None
        assert all(a['charges'] is None for a in slot['abilities'].values())
    row = reader.read(np.zeros((720, 1280, 3), dtype=np.uint8))
    assert row == {'layout_status': 'unsupported_resolution', 'slots': []}


def test_report_counts_missing_slots_as_abstentions_not_correct_predictions():
    row = {'map_id': '274-m2', 'split': 'dev', 'layout_status': 'unsupported_resolution', 'slots': []}
    result = hud.summarize([row])
    group = result['sources']['274-m2']
    assert group['abstained']['name'] == 10 and group['abstained']['ability_slots'] == 30
    assert group['accuracy'] is None and group['reference_count'] == 0
    assert result['independent_reference_writes'] == 0


def test_runner_uses_verified_media_resumes_and_versions_configuration(tmp_path, monkeypatch):
    batch = tmp_path / 'batch'
    batch.mkdir()
    selected = {'id': '270-m1-frame-000', 'map_id': '270-m1', 'split': 'train', 'kind': 'frame',
                'asset_id': 'video', 'round_num': 2, 'video_ms': 1000.}
    source = {'map_id': '270-m1', 'split': 'train', 'asset_id': 'video', 'media_path': str(tmp_path / 'verified.mp4')}
    manifest, selection = {'sources': [source]}, {'rows': [selected]}
    hud.immutable_json(batch / 'run-manifest.json', manifest)
    hud.immutable_json(batch / 'selection.json', selection)
    hud.immutable_json(batch / 'source-plan.json', {'sources': [{**source, 'media_path': 'unverified-decoy.mp4'}]})
    monkeypatch.setattr(hud, 'verify_batch', lambda *args, **kwargs: (manifest, selection))
    class Reader:
        def __init__(self, *args):
            pass

        def read(self, frame):
            return {'layout_status': 'layout_unverified', 'slots': []}
    monkeypatch.setattr(hud, 'HudReader', Reader)
    decoded = []
    def frames(path, *args, **kwargs):
        decoded.append(path)
        yield 1000., np.zeros((1080, 1920, 3), dtype=np.uint8)
    monkeypatch.setattr(hud.media, 'frames', frames)
    layout = tmp_path / 'layout.json'
    config = hud.read(hud.CONFIG)
    hud.store.atomic_json(layout, config)
    def run():
        return hud.run(batch, tmp_path / 'dependency', layout, tmp_path / 'runs', 'train', 1, 'none')
    first = run()
    assert decoded == [Path(source['media_path'])]
    assert run() == first and len(decoded) == 1
    config['gates']['agent_min_margin'] = .1
    hud.store.atomic_json(layout, config)
    second = run()
    assert second != first and (first / 'candidates.json').is_file()
    image = next((second / 'images').glob('*.png'))
    image.write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='evidence modified'):
        run()
