from copy import deepcopy
from pathlib import Path
import cv2
import numpy as np
import pytest
from src.vod_enrichment.hud_information import HudInformation,native_regions,integer_candidate
from src.vod_enrichment.recognition_review import read

LAYOUT=Path(__file__).resolve().parents[1]/'src/vod_enrichment/hud_americas2026.json'
ROSTER=[dict(player_uid='p',name='alpha',agent='omen',team_uid='team')]


def reading(pts,**changes):
    raw=dict(name=dict(value='alpha',score=.99,observed_at_ms=pts),agent=dict(value='omen'),
        health=dict(value=10,score=.96),armor=dict(value=25,score=.9),
        health_bar_evidence=dict(active_candidate=True,version='bar-v2'),death_card=False,
        abilities={'ability_2':dict(charges=2,raw={'charges':2})},ultimate=dict(points=3,ready=False))
    raw.update(changes)
    return dict(video_ms=pts,layout='active',slots=[raw])


def module(tmp_path,**kw):
    return HudInformation(LAYOUT,ROSTER,tmp_path,asset_id='video',**kw)


def test_native_regions_preserve_right_source_pixels_and_physical_skill_order():
    cfg=read(LAYOUT);left=native_regions(cfg,'active',0,(1080,1920,3));right=native_regions(cfg,'active',5,(1080,1920,3))
    for key in ('card','player_name','health'):
        x,y,w,h=left[key];assert right[key]==[1920-x-w,y,w,h]
    x,y,w,h=left['ability_3'];assert right['ability_1']==[1920-x-w,y,w,h]
    assert native_regions(cfg,'unverified',0,(1080,1920,3))=={}


def test_native_name_and_card_are_unmasked_only_death_derivative_is_masked(tmp_path):
    frame=np.full((1080,1920,3),210,dtype=np.uint8);original=frame.copy()
    out=module(tmp_path,death_input=True).observe(frame,reading(0));s=out['slots'][0]
    x,y,w,h=s['card']['box_px'];assert np.array_equal(cv2.imread(s['card']['path']),frame[y:y+h,x:x+w])
    assert np.all(cv2.imread(s['crops']['player_name']['path'])==210)
    derived=s['crops']['death_model_input'];assert derived['native'] is False
    assert np.any(cv2.imread(derived['path'])==127)
    assert np.array_equal(frame,original)
    assert s['fields']['health']['crop']['native'] is True


def test_missing_hp_does_not_erase_identity_armor_or_calibrated_alive_card(tmp_path):
    m=module(tmp_path);frame=np.zeros((1080,1920,3),dtype=np.uint8)
    for pts in (0,200,400):
        out=m.observe(frame,reading(pts,health=dict(value=None,reason='template_unmatched'),
            card_visual=dict(state='alive_visible',accepted=True,calibration_id='fixture-calibration')))
    f=out['slots'][0]['fields']
    assert f['identity']['value']=='p'
    assert f['life']['value']=='alive'
    assert f['health']['value'] is None and f['health']['unknown_reason']=='template_unmatched'
    assert f['armor']['value']==25
    assert f['health_readability']['value'] is None


def test_visual_marks_are_not_skill_charges_or_cast_events(tmp_path):
    out=module(tmp_path).observe(np.zeros((1080,1920,3),dtype=np.uint8),reading(0))
    fields=out['slots'][0]['fields']
    assert fields['ability_2_visible_marks']['value']==2
    assert fields['ability_2_resource']['value'] is None
    assert fields['ability_2_resource']['temporal']['ability_id'] is None
    assert fields['ultimate_points']['value']==3
    assert fields['ultimate_required']['value'] is None
    assert fields['resource_change_events']['value'] is None


def test_numeric_failure_is_never_zero_or_a_death_label_and_conflicts_stay_local(tmp_path):
    m=module(tmp_path);frame=np.zeros((1080,1920,3),dtype=np.uint8)
    for pts in (0,200,400):
        out=m.observe(frame,reading(pts,health=dict(value=1,score=.95),
            card_visual=dict(state='dead_visible',accepted=True,calibration_id='fixture-calibration')))
    fields=out['slots'][0]['fields']
    assert fields['life']['value'] is None
    assert fields['life']['temporal']['internal_state']=='conflict'
    assert fields['health']['value']==1 and fields['health_life_conflict']['value'] is True
    assert fields['armor']['value']==25
    assert integer_candidate({'value':None},0,100)[0] is None
    assert integer_candidate({'value':0},0,100)[0]==0


def test_unknown_layout_has_ten_unknown_slots_and_never_uses_history_as_hp(tmp_path):
    m=module(tmp_path);frame=np.zeros((1080,1920,3),dtype=np.uint8)
    m.observe(frame,reading(0));data=reading(200);data['layout']='unverified'
    out=m.observe(frame,data)
    assert len(out['slots'])==10
    assert out['slots'][0]['fields']['health']['value'] is None
    assert out['slots'][0]['fields']['health']['unknown_reason']=='layout_unverified'
    assert out['slots'][0]['card'] is None
    with pytest.raises(ValueError,match='increase'):m.observe(frame,data)


def test_identity_unknown_does_not_discard_numeric_roi_reading(tmp_path):
    out=module(tmp_path).observe(np.zeros((1080,1920,3),dtype=np.uint8),reading(0,name={'value':None}))
    f=out['slots'][0]['fields']
    assert f['identity']['value'] is None
    assert f['health']['value']==10 and f['health']['player_uid'] is None
    assert f['life']['value'] is None


def test_uncalibrated_dead_card_cannot_override_alive_evidence(tmp_path):
    m=module(tmp_path);frame=np.zeros((1080,1920,3),dtype=np.uint8)
    for pts in (0,200,400):
        out=m.observe(frame,reading(pts,card_visual=dict(state='dead_visible',accepted=False,score=.999)))
    f=out['slots'][0]['fields']
    assert f['life']['value']=='alive'
    assert 'positive_hp_vs_dead_card' in f['life_evidence_conflicts']['value']
    assert f['card_state']['raw_score']==.999


def test_skill_count_without_underlying_visual_observation_stays_unknown(tmp_path):
    out=module(tmp_path).observe(np.zeros((1080,1920,3),dtype=np.uint8),reading(0,
        abilities={'ability_2':dict(charges=2,raw=None)}))
    assert out['slots'][0]['fields']['ability_2_visible_marks']['value'] is None


@pytest.mark.parametrize('value',[True,-1,101,float('nan'),float('inf'),2.5])
def test_invalid_hp_candidates_do_not_escape_field_validation(value):
    assert integer_candidate({'value':value},0,100)[0] is None
