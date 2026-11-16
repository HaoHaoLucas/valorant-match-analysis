from copy import deepcopy
import json

import pytest

from src.vod_enrichment.recognition_review import (
    action_to_video, check_source, import_reviews, validate_review,
)


def test_protected_material_cannot_enter_expansion():
    for args in [('272-m1','train',1), ('272-m1','development',1),
                 ('270-m1','train',13), ('274-m2','train',2), ('134-m1','independent_test',2)]:
        with pytest.raises(ValueError):
            check_source(*args)
    check_source('134-m1','train',2)
    check_source('274-m2','development',2)


def test_sampling_time_mapping_rejects_pause_and_end_boundary():
    config = dict(rounds=[dict(round_num=2,segments=[dict(kind='live',
        video_start_ms=1000,video_end_ms=2000,action_start_ms=0,action_end_ms=1000)])])
    assert action_to_video(config,2,500) == 1500
    with pytest.raises(ValueError):
        action_to_video(config,2,1000)


def agent():
    return dict(task='agent',is_player=True,center_confirmed=True,center_px=[10,20],
        minimap_box=[0,0,100,100],diameter_px=22,agent_readable=True,agent='sova',
        colour_readable=True,colour='teal',observer_enlarged=False,occlusion='none',prediction_seen=False)


@pytest.mark.parametrize('changes',[dict(center_px=[float('nan'),20]),dict(center_px=[100,20]),
    dict(diameter_px=0),dict(center_confirmed=False),dict(prediction_seen=None),
    dict(agent=None),dict(is_player=False)])
def test_completed_agent_review_cannot_bypass_visual_contract(changes):
    row = agent(); row.update(changes)
    with pytest.raises(ValueError):
        validate_review(row)


def test_indistinct_real_player_can_be_retained_without_agent_label():
    row = agent(); row.update(agent_readable=False,agent=None)
    validate_review(row)


def test_vyse_annotation_is_importable_without_expanding_model_classes():
    from src.vod_enrichment.recognition_data import AGENTS, ANNOTATION_AGENTS
    row=agent();row['agent']='vyse'
    validate_review(row)
    assert 'vyse' in ANNOTATION_AGENTS
    assert 'vyse' not in AGENTS


@pytest.mark.parametrize('split',['train','development'])
def test_assisted_human_labels_are_explicit_and_only_for_development_material(split):
    row=agent();row.update(prediction_seen=True,annotation_mode='assisted',split=split)
    validate_review(row)


@pytest.mark.parametrize('changes',[dict(split='independent_test'),dict(split='calibration'),
    dict(annotation_mode='manual'),dict(prediction_seen=False)])
def test_assisted_labels_cannot_claim_blindness_or_enter_calibration_and_test(changes):
    row=agent();row.update(prediction_seen=True,annotation_mode='assisted',split='train');row.update(changes)
    with pytest.raises(ValueError):validate_review(row)


def test_hud_annotation_and_boundary_must_bind_actual_pts():
    row = dict(task='hud_life',timeline=[dict(video_ms=t) for t in (0,200,400)],
        annotation_video_ms=400,player_name='Test',team_name='Team',layout_supported=True,
        readable=True,card_state='dead_visible',life_state='dead',special_state='none_observed',
        last_alive_ms=0,first_dead_ms=200,prediction_seen=False)
    validate_review(row)
    for change in [dict(annotation_video_ms=300),dict(first_dead_ms=0),dict(first_dead_ms=300)]:
        altered = dict(row,**change)
        with pytest.raises(ValueError): validate_review(altered)


def test_import_rejects_provenance_changes_and_preserves_partial_reviews(tmp_path):
    batch=tmp_path/'batch';batch.mkdir()
    row=dict(agent(),sample_id='a',map_id='134-m1',round_num=2,split='train',files={},
        verified=False,reviewer=None,reviewer_type=None,label_source=None)
    original=dict(samples=[row],sources={'134':{'split':'train'}})
    (batch/'review-manifest.json').write_text(json.dumps(original))
    data=deepcopy(original);data['samples'][0].update(verified=True,reviewer='fixture',
        reviewer_type='human',label_source='human_video')
    incoming=tmp_path/'reviewed.json';incoming.write_text(json.dumps(data))
    assert import_reviews(batch,incoming,tmp_path/'out')['samples']==1
    data['samples'][0]['split']='development';incoming.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='Protected'):
        import_reviews(batch,incoming,tmp_path/'out2')
