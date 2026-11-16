import copy
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from src.vod_enrichment import store
from src.vod_enrichment import trajectory_stage0 as stage
from src.vod_enrichment import trajectory_successor as successor


def _formal_plan(tmp_path):
    sources = []
    confirmation = {}
    for index, (map_id, (split, map_name)) in enumerate(stage.MAPS.items()):
        media = tmp_path / f'v{index}.mp4'
        media.write_bytes(f'fixture-video-{index}'.encode())
        rounds = [{'round_num': number, 'start_ms': start, 'end_ms': end}
                  for number, start, end in ((2, 0, 9000), (13, 10000, 19000), (17, 20000, 29000))]
        windows = []
        for i in range(10):
            rnd = rounds[i % len(rounds)]
            start = rnd['start_ms'] + 200 + i * 700
            end = start + 300
            windows.append({'round_num': rnd['round_num'], 'start_ms': start, 'end_ms': end,
                            'selection_source': 'original_video',
                            'selection_evidence': 'fixture only'})
        sources.append({'map_id': map_id, 'map_name': map_name, 'split': split,
                        'series_id': map_id.split('-')[0], 'asset_id': f'asset{index}',
                        'source_video_id': f'video{index}', 'media_path': str(media),
                        'roi_px': [0, 0, 64, 64], 'prediction_exposed': True,
                        'registration_candidate': {'homography': [[1, 0, 0], [0, 1, 0], [0, 0, 1]]},
                        'rounds': rounds, 'challenge_windows': windows})
        confirmation[map_id] = {'rounds': [
            {'round_num': r['round_num'], 'start_ms': r['start_ms'], 'end_ms': r['end_ms'],
             'confirmed': True, 'selection_source': 'original_video',
             'selection_evidence': 'fixture only'} for r in rounds]}
    return {'version': stage.VERSION, 'seed': 42, 'sources': sources,
            'holdout_audit': {'status': 'eligibility_unverified', 'predictions_read': False},
            'boundary_confirmation': {'reviewer': 'fixture', 'reviewer_type': 'human',
                                       'reviewed_at': '2026-10-20T00:00:00Z', 'sources': confirmation},
            'review_intake': {'status': 'fixture'},
            'challenge_window_intake': {'selector_id': 'a' * 64,
                                        'submission_path': 'fixture',
                                        'submission_sha256': 'b' * 64}}


def _install_setup(root):
    manifest = stage.read(root / 'run-manifest.json')
    inputs = {}
    for source in manifest['sources']:
        inp = stage.draft_input(source)
        inp['roster_prefill'] = None
        inp['map_name'] = source['map_name']
        inp['roster_verified'] = True
        inp['roster_reviewer'] = 'fixture'
        evidence = {'asset_id': source['asset_id'], 'video_ms': 1, 'frame_ms': 16.7}
        inp['roster_evidence'] = [evidence]
        for i, player in enumerate(inp['roster']):
            player['name'] = f'Fixture {i}'
            player['agent'] = 'omen'
        for rnd in inp['rounds']:
            rnd.update(verified=True, reviewer='fixture', reviewer_type='human', evidence=[evidence])
        inputs[source['map_id']] = inp
    payload = {'version': stage.VERSION, 'batch_id': root.name, 'reviewer': 'fixture',
               'reviewer_type': 'human', 'reviewed_at': '2026-10-20T01:00:00Z',
               'inputs': inputs, 'skills': []}
    path = root / 'fixture-setup.json'
    store.atomic_json(path, payload)
    stage.import_setup(root, path)


def _review(item):
    return {'id': item['id'], 'image_sha256': item['image_sha256'], 'status': 'confirmed',
            'fully_checked': True, 'note': 'fixture only', 'reviewer': 'fixture reviewer',
            'reviewer_type': 'human', 'reviewed_at': '2026-10-20T02:00:00Z',
            'annotations': [{'class_name': 'player_icon', 'instance_id': 'fixture',
                             'box': [4, 4, 20, 20], 'center_readable': True, 'center_px': [12, 12],
                             'occlusion': 'none', 'player_slot': 1, 'map_point': None}],
            'life_states': ['alive'] + ['unknown'] * 9, 'view_status': 'valid',
            'review_seconds': 1}


def _install_blind_reviews(root):
    stage.export_pages(root)
    packets = [stage.read(path) for path in (root / 'review-packets').glob('*/packet.json')]
    for packet in packets:
        if packet.get('review_group') != 'blind' or packet.get('kind') != 'frame':
            continue
        incoming = root / f'fixture-{packet["packet_id"][:8]}.json'
        store.atomic_json(incoming, {'version': stage.VERSION, 'packet_id': packet['packet_id'],
                                     'reviews': [_review(item) for item in packet['images']]})
        stage.import_reviews(root, incoming)


def _freeze_as_legacy(root, tmp_path):
    manifest = stage.read(root / 'run-manifest.json')
    plan = stage.read(root / 'source-plan.json')
    setup = stage.read(root / 'setup-reviewed.json')
    quality = stage.read(root / 'quality.json')
    selection = stage.read(root / 'selection.json')
    reviews = stage.read(root / 'reviews.json')
    config = stage.read(root / 'acceptance-config.json')
    plan['version'] = 'trajectory-stage0-4'
    manifest.update(version='trajectory-stage0-4', protocol='trajectory-stage0-4',
                    code_sha256='legacy-fixture', source_plan_sha256=store.digest(plan))
    setup.update(version='trajectory-stage0-4')
    quality.update(version='trajectory-stage0-4', protocol='trajectory-stage0-4',
                   validation_origin='production', status='reference_pending',
                   stage0_complete=False, reference_complete=False)
    config.update(version='trajectory-stage0-4', protocol='trajectory-stage0-4')
    reviews.update(version='trajectory-stage0-4')
    manifest['acceptance_config_sha256'] = store.digest(config)
    new_id = store.digest(manifest)[:20]
    setup['batch_id'] = new_id
    quality['batch_id'] = new_id
    selection['batch_id'] = new_id
    for name, value in [('run-manifest.json', manifest), ('source-plan.json', plan),
                        ('setup-reviewed.json', setup), ('quality.json', quality),
                        ('selection.json', selection), ('reviews.json', reviews),
                        ('acceptance-config.json', config)]:
        store.atomic_json(root / name, value)
    destination = tmp_path / 'legacy' / new_id
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(root, destination)
    return destination


@pytest.fixture
def source_batch(tmp_path, monkeypatch):
    value = _formal_plan(tmp_path)

    def decode(path, target_ms, end_ms):
        rng = np.random.default_rng(int(target_ms * 1000) + (1 if path.name == 'v0.mp4' else 2))
        return target_ms, rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)

    def clip(path, start_ms, end_ms, destination):
        destination.write_bytes(b'fixture-clip')
        return {'source_pts_ms': [start_ms, end_ms - 1], 'source_start_s': start_ms / 1000,
                'frame_times': [0, (end_ms - start_ms - 1) / 1000], 'preview_reencoded': True}

    monkeypatch.setattr(stage, 'decode_image', decode)
    monkeypatch.setattr(stage, 'export_clip', clip)
    root = stage.prepare(value, output=tmp_path / 'batches', inventory=False, formal=True)
    _install_setup(root)
    _install_blind_reviews(root)
    stage.report(root)
    return _freeze_as_legacy(root, tmp_path)


@pytest.fixture
def prepared_target(source_batch, tmp_path):
    plan_path = tmp_path / 'source-plan-v5.json'
    successor.successor_plan(source_batch, plan_path)
    target = stage.prepare(stage.read(plan_path), output=tmp_path / 'targets', inventory=False, formal=True)
    return target, plan_path


def test_successor_plan_preserves_windows_and_roi(source_batch, tmp_path):
    source_plan_path = source_batch / 'source-plan.json'
    before = successor._sha256(source_plan_path)
    output = tmp_path / 'source-plan-v5.json'
    result = successor.successor_plan(source_batch, output)
    value = stage.read(output)
    original = stage.read(source_plan_path)
    assert result['protocol'] == stage.VERSION
    assert value['version'] == stage.VERSION
    assert value['parent_batch'] == str(source_batch.resolve())
    assert value['seed'] == original['seed']
    assert [row['challenge_windows'] for row in value['sources']] == [row['challenge_windows'] for row in original['sources']]
    assert [row['roi_px'] for row in value['sources']] == [row['roi_px'] for row in original['sources']]
    assert successor._sha256(source_plan_path) == before


def test_migration_preserves_twenty_reviews_and_opens_assisted_pages(source_batch, prepared_target, tmp_path):
    target, _ = prepared_target
    receipt_path = tmp_path / 'migration.json'
    result = successor.migrate(source_batch, target, downloads=None, receipt=receipt_path,
                               write_entrypoint=False)
    reviews = stage.read(target / 'reviews.json')['rows']
    assert result['new_human_reviews'] == 0 and len(reviews) == 20
    assert {row['reviewer'] for row in reviews.values()} == {'fixture reviewer'}
    assert all(row['migrated_from']['batch_id'] == source_batch.name for row in reviews.values())
    pages = stage.read(target / 'pages.json')
    assisted = [page for page in pages if page.get('kind') == 'frame' and page.get('review_group') == 'assisted']
    assert len(assisted) == 2 and all(page['items'] == 40 for page in assisted)
    assert (target / 'review.html').read_text(encoding='utf-8').find('辅助帧') >= 0
    assert result['source_batch_unchanged']
    checked = successor.verify(source_batch, target, receipt_path)
    assert checked['reviews'] == 20
    progress = successor.progress(target)
    assert progress['stage0_complete'] is False
    assert progress['sources'][0]['assisted_frames_remaining'] == 40
    assert progress['sources'][0]['landmarks_remaining'] == 9
    # Re-running migration is idempotent and does not create new reviews.
    successor.migrate(source_batch, target, downloads=None, receipt=tmp_path / 'migration-2.json',
                      write_entrypoint=False)
    assert len(stage.read(target / 'reviews.json')['rows']) == 20


def test_later_downloaded_revision_blocks_migration(source_batch, prepared_target, tmp_path):
    target, _ = prepared_target
    downloads = tmp_path / 'downloads'
    downloads.mkdir()
    source_reviews = stage.read(source_batch / 'reviews.json')['rows']
    packet_ids = sorted({row['packet_id'] for row in source_reviews.values()})
    for index, packet_id in enumerate(packet_ids):
        records = [copy.deepcopy(row) for row in source_reviews.values() if row['packet_id'] == packet_id]
        if index == 0:
            records[0]['reviewed_at'] = '2030-01-01T00:00:00Z'
            records[0]['annotations'][0]['center_px'] = [13, 13]
        store.atomic_json(downloads / f'body-review-{packet_id[:12]}.json',
                          {'packet_id': packet_id, 'reviews': records})
    (downloads / 'challenge-windows-submission-aaaaaaaaaaaa.json').write_text('{}', encoding='utf-8')
    receipt = tmp_path / 'blocked.json'
    with pytest.raises(ValueError, match='conflict'):
        successor.migrate(source_batch, target, downloads=downloads, receipt=receipt,
                          write_entrypoint=False)
    assert stage.read(receipt)['status'] == 'blocked'
    assert not (target / 'reviews.json').exists()


def test_backup_copies_and_verifies_evidence(source_batch, tmp_path):
    selector = tmp_path / 'selector'
    selector.mkdir()
    (selector / 'index.html').write_text('fixture', encoding='utf-8')
    intake = tmp_path / 'intake'
    intake.mkdir()
    (intake / 'receipt.json').write_text('{}', encoding='utf-8')
    downloads = tmp_path / 'downloads'
    downloads.mkdir()
    source_reviews = stage.read(source_batch / 'reviews.json')['rows']
    for packet_id in sorted({row['packet_id'] for row in source_reviews.values()}):
        records = [row for row in source_reviews.values() if row['packet_id'] == packet_id]
        store.atomic_json(downloads / f'body-review-{packet_id[:12]}.json',
                          {'packet_id': packet_id, 'reviews': records})
    (downloads / 'challenge-windows-submission-aaaaaaaaaaaa.json').write_text('{}', encoding='utf-8')
    output = tmp_path / 'backup'
    result = successor.backup(source_batch, downloads, output,
                              challenge_selector=selector, review_intake=intake)
    manifest = stage.read(output / 'backup-manifest.json')
    assert result['files'] == len(manifest['entries'])
    assert successor._verify_entries(manifest['entries']) == []
    first = Path(manifest['entries'][0]['destination'])
    first.write_bytes(b'changed')
    assert successor._verify_entries(manifest['entries'])
