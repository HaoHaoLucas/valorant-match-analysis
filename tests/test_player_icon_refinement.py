import copy
import json

import cv2
import numpy as np
import pytest

from src.vod_enrichment import player_icon_refinement as refine, store
from src.vod_enrichment import player_icon_rib_review as review
from src.vod_enrichment import rib_snapshot_training as training


def fixture_row(tmp_path):
    image = np.full((80, 80, 3), 65, np.uint8)
    cv2.circle(image, (40, 39), 8, (150, 220, 160), -1, cv2.LINE_AA)
    cv2.circle(image, (40, 39), 6, (45, 30, 25), -1, cv2.LINE_AA)
    cv2.line(image, (38, 35), (42, 43), (190, 180, 155), 3, cv2.LINE_AA)
    path = tmp_path/'source.png'
    cv2.imwrite(str(path), image)
    row = dict(id='f', width=80, height=80, image_path=str(path), image_sha256=review.sha256(path),
               map_id='270-m1', split='train', rib_cues=[], asset_id='v', clip_path=str(path),
               annotations=[dict(box=[34, 33, 52, 51], rib_player_id='7')])
    return row, image


def test_clear_ring_moves_only_existing_box_with_provenance(tmp_path):
    row, image = fixture_row(tmp_path)
    original = copy.deepcopy(row)
    result = refine.refine_row(row, image)['annotations'][0]
    assert result['status'] == 'adjusted'
    assert np.linalg.norm(np.array(refine._midpoint(result['box']))-[40, 39]) <= 1
    assert result['box'][2]-result['box'][0] == result['box'][3]-result['box'][1] == 18
    assert result['shift_px'] <= 6
    assert result['original_box'] == row['annotations'][0]['box']
    assert result['annotation_id'] == 'rib:f:7'
    assert row == original


def test_overlap_blank_or_human_review_is_never_auto_corrected(tmp_path):
    row, image = fixture_row(tmp_path)
    row['annotations'].append(dict(box=[40, 34, 58, 52], rib_player_id='8'))
    assert all(a['status'] == 'unchanged' for a in refine.refine_row(row, image)['annotations'])
    row['annotations'].pop()
    assert refine.refine_row(row, np.zeros_like(image))['annotations'][0]['status'] == 'unchanged'
    row['annotations'][0]['identity_reviewed'] = True
    assert refine.refine_row(row, image)['annotations'][0]['reason'] == '保留已有人工核验'


def test_far_away_portrait_is_not_pulled_into_a_box(tmp_path):
    row, image = fixture_row(tmp_path)
    row['annotations'][0]['box'] = [12, 12, 30, 30]
    assert refine.refine_row(row, image)['annotations'][0]['status'] == 'unchanged'


def test_assistance_keeps_packet_id_and_rejects_changed_source(tmp_path, monkeypatch):
    row, image = fixture_row(tmp_path)
    store.atomic_json(tmp_path/'proposals.json', dict(version=training.VERSION,
                      initial_box_source='rib', box_size_px=18, rows=[row]))
    store.atomic_json(tmp_path/'selection.json', dict(rows=[row]))
    monkeypatch.setattr(store, 'asset_path', lambda *args: tmp_path/'source.png')
    before = review.write_pages(tmp_path)
    packet = tmp_path/'review-packets'/before['pages'][0]['packet_id'][:20]/'packet.json'
    frozen = packet.read_bytes()
    hashes = {p: review.sha256(tmp_path/p) for p in ('proposals.json', 'selection.json')}
    refine.prepare(tmp_path)
    after = review.write_pages(tmp_path)
    assert before['pages'] == after['pages']
    assert packet.read_bytes() == frozen
    assert 'visual_hints' in (packet.parent/'review.html').read_text(encoding='utf8')
    assert hashes == {p: review.sha256(tmp_path/p) for p in hashes}
    (tmp_path/'source.png').write_bytes(b'changed pixels')
    with pytest.raises(ValueError, match='pixels changed'):
        refine.load_verified(tmp_path)


def test_stable_ids_distinguish_deletion_and_addition_even_when_count_is_equal(tmp_path):
    row, _ = fixture_row(tmp_path)
    store.atomic_json(tmp_path/'proposals.json', dict(rows=[row]))
    store.atomic_json(tmp_path/'train-human-reviews.json', dict(rows={'f': dict(
        status='confirmed', annotations=[dict(box=[33, 32, 51, 50], annotation_id='manual:new')],
        review_duration_ms=1200, review_duration_method='active_visible_v1')}))
    metrics = training._metrics(tmp_path)
    assert metrics['removed_boxes'] == metrics['added_boxes'] == 1
    assert metrics['box_center_movement_px'] == []
    assert metrics['active_review_duration_ms'] == [1200]


def test_manual_movement_is_separate_from_visual_correction(tmp_path):
    row, _ = fixture_row(tmp_path)
    store.atomic_json(tmp_path/'proposals.json', dict(version=training.VERSION, rows=[row]))
    store.atomic_json(tmp_path/'selection.json', {})
    hints = refine.prepare(tmp_path)
    a = hints['rows']['f']['annotations'][0]
    store.atomic_json(tmp_path/'train-human-reviews.json', dict(rows={'f': dict(
        status='confirmed', annotations=[dict(box=a['box'], annotation_id=a['annotation_id'],
              visual_refinement=dict(applied=True, source_sha256=hints['sha256']))])}))
    metrics = training._metrics(tmp_path)
    assert metrics['box_center_movement_px'] == [0]
    assert metrics['rib_to_final_center_movement_px'][0] > 0
