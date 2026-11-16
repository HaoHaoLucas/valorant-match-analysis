import copy
import hashlib

import numpy as np
from PIL import Image
import pytest

from src.vod_enrichment.agent_identity_clean import clean_manifest, pixel_hash, run


def sample(tmp_path, sid='one', agent='sova', image=None, box=None, parent='frame1', source='public:test'):
    image = image or Image.fromarray(np.random.default_rng(42).integers(0, 255, (64, 64, 3), dtype=np.uint8))
    path = tmp_path/f'{sid}.png'
    image.save(path)
    box = box or [10, 10, 30, 30]
    return dict(sample_id=sid, image_path=str(path), image_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                image_pixel_sha256=pixel_hash(image), pixel_sha256=pixel_hash(image.crop(box)),
                bbox_xyxy=box, original_class_name='Ally_'+agent.title(), candidate_agent=agent,
                source_id=source, parent_frame=parent, review_state='pending', label_source='public_yolo',
                agent=None, identity_eligible=False, geometry_eligible=False, split='train')


def test_same_pixels_different_agents_quarantines_both(tmp_path):
    a = sample(tmp_path)
    b = sample(tmp_path, 'two', 'viper')
    original = dict(samples=[a, b])
    before = copy.deepcopy(original)
    clean, _ = clean_manifest(original)
    assert original == before
    assert all(r['cleaning']['status'] == 'quarantined' for r in clean['samples'])
    assert all('identical_pixels_conflicting_labels' in r['cleaning']['reasons'] for r in clean['samples'])
    assert all(r['agent'] is None and not r['identity_eligible'] for r in clean['samples'])


def test_exact_duplicates_have_live_representative(tmp_path):
    a = sample(tmp_path)
    b = sample(tmp_path, 'two', parent='different-frame')
    clean, _ = clean_manifest(dict(samples=[a, b]))
    assert sorted(r['cleaning']['status'] for r in clean['samples']) == ['candidate', 'redundant']
    duplicate = next(r for r in clean['samples'] if r['cleaning']['status'] == 'redundant')
    keep = next(r for r in clean['samples'] if r['cleaning']['status'] == 'candidate')
    assert duplicate['cleaning']['duplicate_of'] == keep['sample_id']


def test_whole_parent_selection_retains_both_sides_same_agent(tmp_path):
    a = sample(tmp_path)
    b = copy.deepcopy(a)
    b.update(sample_id='enemy', original_class_name='Enemy_Sova', bbox_xyxy=[35, 35, 55, 55])
    with Image.open(b['image_path']) as im:
        b['pixel_sha256'] = pixel_hash(im.crop(b['bbox_xyxy']))
    im = Image.fromarray(np.random.default_rng(9).integers(0, 255, (64, 64, 3), dtype=np.uint8))
    c = sample(tmp_path, 'alternate', image=im)
    d = copy.deepcopy(c)
    d.update(sample_id='alternate-enemy', original_class_name='Enemy_Sova', bbox_xyxy=b['bbox_xyxy'])
    d['pixel_sha256'] = pixel_hash(im.crop(d['bbox_xyxy']))
    clean, selected = clean_manifest(dict(samples=[a, b, c, d]))
    kept = [r for r in clean['samples'] if r['cleaning']['status'] == 'candidate']
    assert len(selected) == 1 and len(kept) == 2
    assert {r['original_class_name'] for r in kept} == {'Ally_Sova', 'Enemy_Sova'}
    assert len({r['image_path'] for r in kept}) == 1


def test_unknown_source_same_frame_number_not_collapsed(tmp_path):
    a = sample(tmp_path, source='public:unknown-source')
    im = Image.fromarray(np.random.default_rng(9).integers(0, 255, (64, 64, 3), dtype=np.uint8))
    b = sample(tmp_path, 'two', source='public:unknown-source', image=im)
    clean, selected = clean_manifest(dict(samples=[a, b]))
    assert not selected
    assert all(r['cleaning']['status'] == 'candidate' for r in clean['samples'])


def test_parent_labels_disagree_keep_for_review(tmp_path):
    a = sample(tmp_path)
    im = Image.fromarray(np.random.default_rng(9).integers(0, 255, (64, 64, 3), dtype=np.uint8))
    b = sample(tmp_path, 'two', agent='viper', image=im)
    clean, selected = clean_manifest(dict(samples=[a, b]))
    assert not selected
    assert all(r['cleaning']['status'] == 'needs_review' for r in clean['samples'])


def test_changed_image_rejected_not_rehashed_as_new_truth(tmp_path):
    a = sample(tmp_path)
    Image.new('RGB', (64, 64), 'red').save(a['image_path'])
    clean, _ = clean_manifest(dict(samples=[a]))
    assert clean['samples'][0]['cleaning']['reasons'] == ['source_hash_mismatch']


def test_tiny_and_uniform_separated_from_negative_labels(tmp_path):
    a = sample(tmp_path, box=[10, 10, 30, 14])
    b = sample(tmp_path, 'uniform', image=Image.new('RGB', (64, 64), 'gray'), parent='other')
    clean, _ = clean_manifest(dict(samples=[a, b]))
    assert clean['samples'][0]['cleaning']['status'] == 'needs_review'
    assert clean['samples'][1]['cleaning']['status'] == 'quarantined'
    assert all(r['agent'] is None for r in clean['samples'])


def test_reviewed_labels_are_not_silently_reprocessed(tmp_path):
    a = sample(tmp_path)
    a['review_state'] = 'human_verified'
    with pytest.raises(ValueError, match='reviewed references'):
        clean_manifest(dict(samples=[a]))


def test_partitions_and_visual_flags_are_reversible(tmp_path):
    import json
    a = sample(tmp_path)
    src = tmp_path/'manifest.json'
    src.write_text(json.dumps(dict(samples=[a])))
    evidence = tmp_path/'visual.jsonl'
    evidence.write_text(json.dumps({**a, 'machine_visual_flags': ['orientation_suspect']}))
    before = src.read_bytes()
    out = tmp_path/'clean'
    report = run(src, out, evidence)
    assert report['statuses'] == {'needs_review': 1}
    assert src.read_bytes() == before
    all_rows = json.loads((out/'manifest.json').read_text())['samples']
    assert all_rows[0]['review_state'] == 'pending' and not all_rows[0]['identity_eligible']
    assert (out/'index.html').is_file() and (out/'media/one.png').is_file()
    with pytest.raises(FileExistsError):
        run(src, out, evidence)
