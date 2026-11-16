import json
from pathlib import Path

import pytest
from PIL import Image

from src.vod_enrichment import agent_identity_bundle as bundle
from src.vod_enrichment.agent_identity_bundle_loader import AgentIdentityBundleDataset


def fixtures(tmp_path):
    image = Image.new('RGB', (7, 7), (30, 85, 190))
    image.putpixel((3, 3), (240, 10, 10))
    path = tmp_path/'native.png'
    image.save(path)
    crop = dict(path=str(path), sha256=bundle.digest(path), pixel_sha256=bundle.pixel_sha256(image),
                model_score=.9, default_gallery_eligible=True, flags=['overlay_possible'])
    public = dict(sample_id='p', candidate_agent='sova', compact_crop=crop, original_split='test',
                  source_id='unknown', quota_group_id='frame:sova')
    local = dict(sample_id='l', native_path=str(path), native_sha256=bundle.digest(path),
                 pixel_sha256=bundle.pixel_sha256(image), split='train', agent='sova',
                 is_player=True, readability='readable', label_trust='human', identity_eligible=True)
    return public, local


def make_bundle(tmp_path, public, local, **kwargs):
    p, l = tmp_path/'public.json', tmp_path/'local.json'
    p.write_text(json.dumps(dict(samples=public)))
    l.write_text(json.dumps(dict(samples=local)))
    return bundle.run(p, l, tmp_path/'out', **kwargs)


def test_cross_source_dedup_prefers_human_and_is_portable(tmp_path):
    p, l = fixtures(tmp_path)
    m = make_bundle(tmp_path, [p], [l])
    human, weak = m['samples'][1], m['samples'][0]
    assert human['pool'] == 'strong_train'
    assert weak['pool'] == 'excluded' and weak['duplicate_of'] == human['sample_id']
    assert human['alias_sample_ids'] == [weak['sample_id']]
    assert m['counts']['pools']['strong_train'] == 1
    assert len(AgentIdentityBundleDataset(tmp_path/'out/manifest.json')) == 1
    assert not Path(human['crop_path']).is_absolute()
    with Image.open(tmp_path/'out'/human['native_crop_path']) as native:
        assert native.size == (7, 7)
    assert 'veto' in m['missing_agents'] and 'miks' not in m['target_agents']


def test_conflicting_pixels_never_majority_vote(tmp_path):
    p, l = fixtures(tmp_path)
    l['agent'] = 'omen'
    m = make_bundle(tmp_path, [p], [l])
    assert all(r['pool'] == 'excluded' for r in m['samples'])
    assert all('identical_pixels_conflicting_labels' in r['allocation_reasons'] for r in m['samples'])


def test_development_duplicate_prevents_leakage(tmp_path):
    p, l = fixtures(tmp_path)
    l['split'] = 'development'
    m = make_bundle(tmp_path, [p], [l])
    assert m['samples'][0]['split'] is None
    assert m['samples'][1]['split'] == 'development'
    assert len(AgentIdentityBundleDataset(tmp_path/'out/manifest.json', split='development')) == 1


def test_public_remains_weak_unknown_readability_and_raw_test_is_not_holdout(tmp_path):
    p, _ = fixtures(tmp_path)
    m = make_bundle(tmp_path, [p], [])
    row = m['samples'][0]
    assert row['origin_split'] == 'test' and row['split'] == 'train'
    assert row['is_player'] is None and row['readability'] is None
    assert row['identity_mask'] and not row['readability_mask']
    assert row['review_state'] == 'pending' and row['risk_flags'] == ['overlay_possible']
    assert len(AgentIdentityBundleDataset(tmp_path/'out/manifest.json')) == 0
    assert len(AgentIdentityBundleDataset(tmp_path/'out/manifest.json', allow_weak=True)) == 1


def test_low_confidence_and_mandatory_geometry_not_training(tmp_path):
    p, _ = fixtures(tmp_path)
    p['compact_crop']['model_score'] = .74
    m = make_bundle(tmp_path, [p], [])
    assert m['samples'][0]['pool'] == 'review'
    assert not m['samples'][0]['identity_mask']


def test_missing_crops_retained_and_full_audit_accounted(tmp_path):
    p, _ = fixtures(tmp_path)
    audit = tmp_path/'audit.json'
    audit.write_text(json.dumps(dict(samples=[dict(sample_id='old', candidate_agent='sova', cleaning=dict(reasons=['duplicate']))])))
    m = make_bundle(tmp_path, [p], [], full_audit=audit)
    old = m['samples'][1]
    assert m['counts']['total'] == 2 and old['pool'] == 'excluded'
    assert 'duplicate' in old['allocation_reasons']
    assert 'crop_path' not in old


def test_tampered_native_rejected(tmp_path):
    p, _ = fixtures(tmp_path)
    p['compact_crop']['sha256'] = '0'*64
    with pytest.raises(ValueError, match='hash mismatch'):
        make_bundle(tmp_path, [p], [])


def test_unknown_not_nonplayer_and_readability_only_is_separate(tmp_path):
    _, l = fixtures(tmp_path)
    l.update(agent=None, readability='unreadable', identity_eligible=False)
    m = make_bundle(tmp_path, [], [l])
    row = m['samples'][0]
    assert row['pool'] == 'readability' and not row['identity_mask'] and row['readability_mask']
    assert row['readability_target'] == 0 and row['identity_target'] == -100
    assert len(AgentIdentityBundleDataset(tmp_path/'out/manifest.json')) == 1


def test_readable_unknown_identity_retains_readability_and_scale_is_not_acceptance(tmp_path):
    _, local = fixtures(tmp_path)
    local.update(agent=None, identity_eligible=False, crop=dict(scale_verified=True))
    manifest = make_bundle(tmp_path, [], [local])
    row = manifest['samples'][0]
    assert row['pool'] == 'readability'
    assert row['readability_target'] == 1 and row['readability_mask']
    assert not row['identity_mask'] and row['identity_target'] == -100
    assert row['human_scale_verified'] and not row['formal_geometry_accepted']


def test_actual_native_bytes_are_preserved(tmp_path):
    public, _ = fixtures(tmp_path)
    manifest = make_bundle(tmp_path, [public], [])
    row = manifest['samples'][0]
    assert (tmp_path/'out'/row['native_crop_path']).read_bytes() == Path(public['compact_crop']['path']).read_bytes()
