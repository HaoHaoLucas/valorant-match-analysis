from copy import deepcopy
from src.vod_enrichment.recognition_data import audit


def manifest():
    return {'sources': {'900': {'split': 'train'}}, 'samples': [dict(
        sample_id='a', series_id='900', map_id='900-m1', round_num=1,
        event_block='r1', split='train', video_ms=100, image_sha256='file',
        pixel_sha256='pixels', source_image_sha256='frame', reviewer='human1',
        reviewer_type='human', verified=True, label_source='human_video',
        task='agent', is_player=True, agent='omen', agent_readable=True,
        colour_readable=True)]}


def test_new_source_requires_explicit_allocation_and_independent_labels():
    data = manifest()
    assert audit(data)['status'] == 'passed'
    data['sources'].clear()
    assert audit(data)['status'] == 'failed'
    data = manifest()
    data['sources']['900'] = dict(split='independent_test', previously_used=False)
    data['samples'][0].update(split='independent_test', prediction_seen=False)
    assert audit(data)['status'] == 'passed'
    data['samples'][0]['prediction_seen'] = True
    assert audit(data)['status'] == 'failed'


def test_augmentation_cannot_escape_parent_or_inflate_quota():
    data = manifest()
    child = dict(data['samples'][0], sample_id='child', parent_sample_id='a')
    data['samples'].append(child)
    assert audit(data)['readiness']['agents']['omen']['clear_real_samples'] == 1
    child['event_block'] = 'r2'
    assert any('parent lineage' in e for e in audit(data)['errors'])


def test_pixel_leakage_across_new_series_and_protected_training():
    data = manifest()
    data['sources']['901'] = dict(split='calibration')
    data['samples'].append(dict(data['samples'][0], sample_id='b', series_id='901',
                                map_id='901-m1', split='calibration'))
    assert any('pixel_sha256 crosses' in e for e in audit(data)['errors'])
    data = manifest()
    data['sources']['900']['protected'] = True
    assert any('protected' in e for e in audit(data)['errors'])


def test_indistinct_real_player_is_valid_reference_not_negative():
    data = manifest()
    data['samples'][0].update(agent=None, agent_readable=False)
    assert audit(data)['status'] == 'passed'
    data['samples'][0].update(is_player=False)
    assert audit(data)['status'] == 'failed'


def test_other_agent_stays_real_and_does_not_fill_nine_agent_training_quotas():
    data=manifest();data['samples'][0]['agent']='other'
    result=audit(data)
    assert result['status']=='passed'
    assert data['samples'][0]['is_player'] is True
    assert all(r['clear_real_samples']==0 for r in result['readiness']['agents'].values())
    data['samples'][0]['agent']='unrecognized_typo'
    assert audit(data)['status']=='failed'
