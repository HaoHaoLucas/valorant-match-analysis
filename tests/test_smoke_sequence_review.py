import copy
import json

import pytest
from PIL import Image

from src.vod_enrichment import smoke_sequence_review as review, store


def setup_packet(root):
    root.mkdir(exist_ok=True)
    store.atomic_json(root/'selection.json', {'events': [], 'clips': []})
    image = root/'source.png'; Image.new('RGB', (64, 64)).save(image)
    source = dict(id='frame', image='source.png', image_sha256=review.sha256(image),
                  split='train', width=64, height=64, source_covered=True, base_revision=None)
    packet = dict(version=review.VERSION, review_split='train', images=[source],
                  selection_sha256=review.sha256(root/'selection.json'))
    pid = store.digest(packet); packet['packet_id'] = pid
    store.atomic_json(root/'review-packets'/pid[:20]/'packet.json', packet)
    record = dict(id='frame', image_sha256=source['image_sha256'], status='confirmed',
                  reviewer='test', reviewer_type='human', reviewed_at='2026-10-19T00:00:00Z',
                  fully_checked=True, note='', temporal_notes=[], annotations=[dict(
                      box=[1, 2, 20, 22], occlusion='partial', instance_id='smoke-1',
                      class_name='moving_marker', phase='moving', center_readable=True)])
    data = dict(version=review.VERSION, packet_id=pid, reviews=[record])
    return source, data


def send(root, data):
    path = root/'export.json'; store.atomic_json(path, data)
    return review.import_review(path, root)


def test_selection_preserves_baseline_and_excludes_uncovered_extras():
    candidates = [dict(cast_id=str(i), split='train', covered=i != 0,
                       map_id='270-m1', round_num=i, video_ms=i) for i in range(9)]
    selected = review.select_events(candidates, {'0', '1'}, {'train': 5})
    assert len(selected) == 5 and {'0', '1'} <= {c['cast_id'] for c in selected}
    assert selected == review.select_events(candidates, {'0', '1'}, {'train': 5})
    with pytest.raises(ValueError): review.select_events(candidates, {'absent'}, {'train': 5})


def test_import_is_human_only_idempotent_and_append_only(tmp_path):
    source, data = setup_packet(tmp_path)
    assert send(tmp_path, data)['imported'] == 1
    assert send(tmp_path, data)['imported'] == 0
    correction = copy.deepcopy(data)
    correction['reviews'][0]['annotations'][0]['box'] = [3, 4, 24, 25]
    with pytest.raises(ValueError, match='Stale'): send(tmp_path, correction)
    correction['reviews'][0]['reviewed_at'] = '2026-10-19T00:01:00Z'
    assert send(tmp_path, correction)['imported'] == 1
    assert len(list((tmp_path/'human-review-history').glob('*.json'))) == 2
    assert not (tmp_path/'val-human-reviews.json').exists()


def test_unchanged_human_review_can_be_exported_from_a_regenerated_packet(tmp_path):
    source,data=setup_packet(tmp_path);send(tmp_path,data)
    original=review.read(tmp_path/'train-human-reviews.json')['rows']['frame']
    packet=review.read(tmp_path/'review-packets'/data['packet_id'][:20]/'packet.json')
    del packet['packet_id'];packet['images'][0].update(base_revision=store.digest(original),initial_review=original)
    pid=store.digest(packet);packet['packet_id']=pid
    store.atomic_json(tmp_path/'review-packets'/pid[:20]/'packet.json',packet)
    data['packet_id']=pid
    assert send(tmp_path,data)['imported']==0
    data['reviews'][0].update(reviewed_at='2026-10-19T00:02:00Z',note='One correction')
    assert send(tmp_path,data)['imported']==1


@pytest.mark.parametrize('changes', [dict(instance_id=''), dict(occlusion='unknown'),
    dict(class_name='unknown'), dict(phase='expanded'), dict(phase='occluded'),
    dict(center_readable=None), dict(box=[-1, 0, 20, 20])])
def test_invalid_sequence_labels_never_reach_registry(tmp_path, changes):
    _, data = setup_packet(tmp_path)
    data['reviews'][0]['annotations'][0].update(changes)
    with pytest.raises(ValueError): send(tmp_path, data)
    assert not (tmp_path/'train-human-reviews.json').exists()


def test_unavailable_video_is_uncertain_not_training_negative(tmp_path):
    source, data = setup_packet(tmp_path); record = data['reviews'][0]
    with pytest.raises(ValueError, match='unaligned|Unaligned'):
        review.validate_record(record, source|dict(source_covered=False), 'train')
    record.update(status='uncertain', note='No minimap', fully_checked=False, annotations=[])
    review.validate_record(record, source|dict(source_covered=False), 'train')
    with pytest.raises(ValueError, match='split|holdout'):
        review.validate_record(record, source|dict(split='test'), 'test')


def test_completely_occluded_object_has_state_and_no_detection_box(tmp_path):
    source, data = setup_packet(tmp_path); record = data['reviews'][0]
    record.update(status='negative', annotations=[], temporal_notes=[dict(instance_id='smoke-1', state='occluded')])
    review.validate_record(record, source, 'train')
    assert send(tmp_path, data)['imported'] == 1


def test_changed_source_and_duplicate_frames_reject_whole_import(tmp_path):
    _, data = setup_packet(tmp_path)
    data['reviews'].append(copy.deepcopy(data['reviews'][0]))
    with pytest.raises(ValueError, match='duplicate'): send(tmp_path, data)
    data['reviews'].pop(); (tmp_path/'source.png').write_bytes(b'changed')
    with pytest.raises(ValueError, match='pixels'): send(tmp_path, data)
    assert not (tmp_path/'train-human-reviews.json').exists()


def test_duplicate_identity_and_contradictory_occlusion_are_rejected(tmp_path):
    source, data = setup_packet(tmp_path); record = data['reviews'][0]
    duplicate=copy.deepcopy(record['annotations'][0]);record['annotations'].append(duplicate)
    with pytest.raises(ValueError,match='duplicate boxes'):review.validate_record(record,source,'train')
    duplicate['class_name']='player_icon'
    with pytest.raises(ValueError,match='share an instance'):review.validate_record(record,source,'train')
    record['annotations'].pop();record['temporal_notes']=[dict(instance_id='smoke-1',state='occluded')]
    with pytest.raises(ValueError,match='fully occluded'):review.validate_record(record,source,'train')
