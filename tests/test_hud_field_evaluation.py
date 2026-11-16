import pytest
from src.vod_enrichment.hud_field_evaluation import evaluate


def observations(value):
    fields=dict(
        health=dict(value=value,crop={'image_sha256':'crop'}),health_readability=dict(value='readable_candidate' if value is not None else None),
        life=dict(value='alive'))
    return [dict(asset_id='v',video_ms=200,slots=[dict(slot_index=0,fields=fields)])]


def reference(value=5,readable=True,verified=True):
    return dict(asset_id='v',video_ms=200,slot_index=0,labels={'health':dict(value=value,readable=readable,
        verified=verified,reviewer='human',reviewer_type='human',label_source='human_video',crop_sha256='crop')})


def test_life_labels_cannot_be_reused_as_numeric_hp_truth():
    refs=[dict(asset_id='v',video_ms=200,slot_index=0,labels={'life':dict(value='alive',verified=True,
        reviewer='human',reviewer_type='human',label_source='human_video')})]
    result=evaluate(observations(10),refs)
    assert result['life_confusion']=={'alive->alive':1}
    assert result['health_numeric_coverage'] is None
    assert result['health_exact_accuracy_when_output'] is None


def test_missing_numeric_prediction_reduces_coverage_and_exact_readable_result():
    result=evaluate(observations(None),[reference()])
    assert result['health_numeric_coverage']==0
    assert result['health_exact_correct_over_readable']==0
    assert result['health_exact_accuracy_when_output'] is None


def test_numeric_zero_is_distinct_from_missing_and_unverified_suggestions_are_not_truth():
    result=evaluate(observations(0),[reference(value=0)])
    assert result['health_exact_accuracy_when_output']==1
    assert evaluate(observations(5),[reference(verified=False)])['counts']=={}
    with pytest.raises(ValueError,match='valid value'):evaluate(observations(5),[reference(value=None)])


def test_field_reference_requires_exact_pts_and_matching_evidence():
    ref=reference();ref['video_ms']=201
    with pytest.raises(ValueError,match='exact'):evaluate(observations(5),[ref])
    ref=reference();ref['labels']['health']['crop_sha256']='different'
    with pytest.raises(ValueError,match='crop'):evaluate(observations(5),[ref])
    with pytest.raises(ValueError,match='Duplicate'):evaluate(observations(5),[reference(),reference()])
