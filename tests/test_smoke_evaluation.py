import copy

import pytest

from src.vod_enrichment import smoke_evaluation as evaluation, smoke_dataset as dataset, store


def reference():
    return {'reviewer':'source reviewer','reviewer_type':'human','prediction_exposed':False,
        'windows':[{'map_id':'3-m1','round_num':1,'asset_id':'v','video_window_ms':[0,10000],'fully_enumerated':True}],
        'instances':[{'reference_id':'r','instance_id':'s','map_id':'3-m1','round_num':1,'asset_id':'v',
            'agent':'omen','center_native':[20,20],'source_height':1080,'video_window_ms':[100,900],'cast_id':'c'}]}


def prediction(**overrides):
    return {'id':'p','map_id':'3-m1','round_num':1,'asset_id':'v','agent':'omen',
            'center_native':[20,20],'video_window_ms':[200,800],'cast_id':'c'}|overrides


def test_missing_detections_are_counted_and_cannot_pass():
    result=evaluation.evaluate(reference(),[])
    assert result['agents']['omen']['center_recall']==0
    assert result['agents']['omen']['cast_coverage']==0
    assert result['passed'] is False


def test_false_assigned_detection_reduces_cast_precision():
    result=evaluation.evaluate(reference(),[prediction(),prediction(id='false',center_native=[80,80])])
    omen=result['agents']['omen']
    assert omen['center_recall']==1 and omen['cast_precision']==.5
    assert omen['false_assigned_instances']==1


def test_unresolved_reference_does_not_inflate_cast_denominator():
    ref=reference();ref['instances'][0]['cast_id']=None
    result=evaluation.evaluate(ref,[prediction()])['agents']['omen']
    assert result['center_recall']==1 and result['cast_precision'] is None
    assert result['cast_coverage'] is None


def test_large_localization_error_not_hidden_by_matching_radius():
    result=evaluation.evaluate(reference(),[prediction(center_native=[30,20])])['agents']['omen']
    assert result['center_recall']==0 and result['center_error_p95_px']==10


def test_bad_prediction_cannot_escape_precision_accounting():
    with pytest.raises(ValueError,match='known agent'):
        evaluation.evaluate(reference(),[prediction(agent=None)])
    with pytest.raises(ValueError,match='finite'):
        evaluation.evaluate(reference(),[prediction(center_native=[float('nan'),20])])
    with pytest.raises(ValueError,match='Unique'):
        evaluation.evaluate(reference(),[prediction(),prediction()])


def test_reference_requires_unexposed_frozen_test_source(tmp_path):
    path=tmp_path/'ref.json';store.atomic_json(path,reference())
    dataset.freeze_splits([{'map_id':'3-m1','role':'calibration','video':{'asset_id':'v'}}],tmp_path)
    with pytest.raises(ValueError,match='held-out'):evaluation.freeze_reference(path,tmp_path)
    ref=reference();ref['prediction_exposed']=True;store.atomic_json(path,ref)
    with pytest.raises(ValueError,match='source-only'):evaluation.freeze_reference(path,tmp_path)


def test_final_reference_is_immutable_and_repeated_frames_not_instances(tmp_path):
    dataset.freeze_splits([{'map_id':'3-m1','role':'holdout','video':{'asset_id':'v'}}],tmp_path)
    path=tmp_path/'ref.json';ref=reference();store.atomic_json(path,ref)
    evaluation.freeze_reference(path,tmp_path)
    ref['instances'][0]['center_native']=[21,20];store.atomic_json(path,ref)
    with pytest.raises(ValueError,match='already frozen'):evaluation.freeze_reference(path,tmp_path)
    ref['instances'].append(copy.deepcopy(ref['instances'][0])|{'reference_id':'r2'})
    store.atomic_json(path,ref)
    with pytest.raises(ValueError,match='adjacent frames'):evaluation.freeze_reference(path,tmp_path)


def test_evaluation_freeze_also_blocks_test_label_changes(tmp_path):
    row={'id':'i','image_sha256':'hash','split':'test','width':100,'height':100,'prediction_exposed':False}
    review={'id':'i','image_sha256':'hash','fully_annotated':True,'reviewer':'source reviewer',
            'reviewer_type':'human','note':'read all source objects','prediction_exposed':False,'annotations':[]}
    store.atomic_json(tmp_path/'manifest.json',{'images':[row]})
    store.atomic_json(tmp_path/'test-reference-freeze.json',{})
    store.atomic_json(tmp_path/'reviews.json',[review])
    with pytest.raises(ValueError,match='frozen'):dataset.review(tmp_path/'reviews.json',tmp_path)
    assert store.digest(dataset.read(tmp_path/'manifest.json'))==store.digest({'images':[row]})


def test_promotion_cannot_trust_a_preexisting_passed_flag(tmp_path):
    store.atomic_json(tmp_path/'acceptance.json',{'passed':True})
    with pytest.raises(ValueError,match='Frozen source reference'):
        evaluation.promote(tmp_path/'predictions.json',tmp_path/'model.json',tmp_path)
    assert not (tmp_path/'active-model.json').exists()
