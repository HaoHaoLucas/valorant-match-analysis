from copy import deepcopy
import pytest
from src.vod_enrichment.hud_health_review import import_reviews,select
from src.vod_enrichment.recognition_review import sha,read
from src.vod_enrichment import store


def packet(tmp_path):
    batch=tmp_path/'batch';batch.mkdir();(batch/'hp.png').write_bytes(b'native-fixture')
    row=dict(unit_id='hp-01',source_sample_id='source-clip',map_id='270-m1',round_num=1,split='train',
        event_block='270-m1:r1',asset_id='video',video_ms=100,slot_index=0,health_path='hp.png',
        files={'hp.png':sha(batch/'hp.png')},prediction_seen=True,annotation_mode='assisted',
        review_status='pending',readable=True,value=10,validity='applicable',reviewer=None,reviewer_type=None,label_source=None)
    manifest=dict(version='hud-health-review-1',samples=[row]);store.atomic_json(batch/'review-manifest.json',manifest)
    return batch,manifest


def reviewed(manifest,**changes):
    data=deepcopy(manifest);data['samples'][0].update(review_status='confirmed',reviewer='human',reviewer_type='human',label_source='human_video',**changes)
    return data


@pytest.mark.parametrize('value,validity',[(0,'applicable'),(10,'stale_or_transition')])
def test_displayed_digits_and_current_hp_validity_remain_separate(tmp_path,value,validity):
    batch,m=packet(tmp_path);path=tmp_path/'reviewed.json';store.atomic_json(path,reviewed(m,value=value,validity=validity))
    import_reviews(batch,path,tmp_path/'import')
    label=read(tmp_path/'import/field-references.json')['references'][0]['labels']['health']
    assert label['value']==value and label['validity']==validity
    assert label['prediction_seen'] is True


def test_missing_number_is_null_and_uncertainty_is_not_verified_numeric_truth(tmp_path):
    batch,m=packet(tmp_path);path=tmp_path/'reviewed.json'
    data=reviewed(m,readable=None,value=None,validity='uncertain');data['samples'][0]['review_status']='uncertain'
    store.atomic_json(path,data);result=import_reviews(batch,path,tmp_path/'import')
    assert result['uncertain']==1
    assert read(tmp_path/'import/field-references.json')['references'][0]['labels']['health']['verified'] is False


@pytest.mark.parametrize('changes',[dict(value=101),dict(readable=False,value=0),dict(validity='not_displayed'),dict(prediction_seen=False),dict(split='development')])
def test_import_rejects_bad_values_and_source_or_exposure_changes(tmp_path,changes):
    batch,m=packet(tmp_path);path=tmp_path/'reviewed.json';store.atomic_json(path,reviewed(m,**changes))
    with pytest.raises(ValueError):import_reviews(batch,path,tmp_path/'import')


def test_selection_does_not_fill_packet_with_adjacent_same_value_or_one_event():
    candidates=[]
    for i in range(60):
        candidates.append(dict(candidate_id=str(i),group='varied',event_block=f'r{i//4}',slot_index=0,
            proposed_value=50,side='left',raw_score=.99,offset_ms=1000+i))
    result=select(candidates)
    assert len(result)==15  # One same-number/slot item per event, no quota padding.
    assert len({r['event_block'] for r in result})==len(result)
