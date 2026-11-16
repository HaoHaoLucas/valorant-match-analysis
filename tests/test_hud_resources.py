import json
from collections import OrderedDict
from pathlib import Path
import numpy as np
import pytest
from src.vod_enrichment.hud_resources import ResourceSemantics,ResourceStability,merge_assisted
from src.vod_enrichment.hud_full_reader import FullReader,reading
from src.vod_enrichment.hud_information import HudInformation,native_regions
from src.vod_enrichment.recognition_review import sha,read
from src.vod_enrichment.hud_field_evaluation import evaluate_resources
from src.vod_enrichment.hud_full_reader import ability_candidates

LAYOUT=Path(__file__).resolve().parents[1]/'src/vod_enrichment/hud_americas2026.json'


def profile(tmp_path):
    p=tmp_path/'profile.json'
    entry=dict(layout_sha256=sha(LAYOUT),game_version='fixture-patch',agent='omen',phase='active',side='left',
        abilities={'1':dict(verified=True,sources=['fixture-human-map'],resource_type='charges',
                           observation='visible_marks',ability_id='fixture-ability',maximum=2)},
        ultimate=dict(verified=True,sources=['fixture-version-cost'],required=7))
    p.write_text(json.dumps(dict(version='fixture-profile',profiles=[entry])))
    return p


def test_semantics_require_exact_version_phase_side_and_source(tmp_path):
    s=ResourceSemantics(profile(tmp_path),sha(LAYOUT),'fixture-patch')
    p,_=s.resolve('omen','active','left')
    assert s.ability(p,1,0)[0]['remaining']==0
    assert s.ability(p,1,None)[0] is None
    assert s.ability(p,1,3)[0] is None
    assert s.resolve('omen','active','right')[0] is None
    assert s.resolve('omen','preround','left')[0] is None
    s.game_version='different';assert s.resolve('omen','active','left')[0] is None
    p['abilities']['1']['sources']=[];assert s.ability(p,1,2)[0] is None


def test_unknown_patch_cannot_activate_even_a_verified_mapping(tmp_path):
    path=profile(tmp_path);data=read(path)
    data['profiles'][0]['game_version']='unverified'
    path.write_text(json.dumps(data))
    s=ResourceSemantics(path,sha(LAYOUT),'unverified')
    assert s.resolve('omen','active','left')==(None,'match_version_unverified')


def test_invalid_verified_skill_configuration_stays_unknown(tmp_path):
    s=ResourceSemantics(profile(tmp_path),sha(LAYOUT),'fixture-patch')
    p,_=s.resolve('omen','active','left')
    p['abilities']['1']['maximum']=None
    value,reason,_=s.ability(p,1,0)
    assert value is None and reason=='invalid_verified_resource_configuration'


def test_reference_strata_use_observed_agent_when_reference_has_none():
    row=dict(asset_id='v',video_ms=0,layout={'value':'active'},slots=[dict(slot_index=0,
        screen_side='right',agent='omen',fields={'credits':dict(value=100,crop={'image_sha256':'c'})})])
    ref=dict(asset_id='v',video_ms=0,slot_index=0,event_block='r1',labels={'credits':dict(
        readable=True,value=100,verified=True,reviewer_type='human',reviewer='x',label_source='human_video',crop_sha256='c')})
    assert evaluate_resources([row],[ref])['fields']['credits']['agent:omen']['accuracy']==1


def test_adapter_resources_survive_unknown_life_and_ultimate_conflict(tmp_path):
    m=HudInformation(LAYOUT,[],tmp_path/'evidence',asset_id='v',semantic_config=profile(tmp_path),game_version='fixture-patch')
    raw=dict(video_ms=0,layout='active',slots=[dict(agent={'value':'omen'},death_card=True,
        abilities={'ability_1':dict(charges=2,raw={'charges':2})},ultimate=dict(points=3,ready=True))])
    f=m.observe(np.zeros((1080,1920,3),np.uint8),raw)['slots'][0]['fields']
    assert f['life']['value'] is None
    assert f['ability_1_resource']['value']['remaining']==2
    assert f['ultimate_required']['value']==7
    assert f['ultimate_points']['value']==3 and f['ultimate_ready']['value'] is True
    assert f['ultimate_conflict']['value'] is True


@pytest.mark.parametrize('phase',['active','preround'])
def test_right_roi_tracks_actual_upstream_physical_swap(phase):
    cfg=read(LAYOUT);left=native_regions(cfg,phase,0,(1080,1920,3));right=native_regions(cfg,phase,5,(1080,1920,3))
    for a,b in [('ability_1','ability_3'),('ability_2','ability_2'),('ability_3','ability_1')]:
        x,y,w,h=left[a];assert right[b]==[1920-x-w,y,w,h]


def test_credits_read_independently_each_changed_pixel_and_keep_zero():
    class OCR:
        def __init__(self):self.calls=[]
        def read(self,crops,**kw):
            self.calls.append(crops);return [reading(str(int(c[0,0,0])),.99) for c in crops]
    r=FullReader.__new__(FullReader);r.credit_cache=OrderedDict();r.text=OCR()
    crops=[dict(side='left',credits=np.zeros((2,2,3),np.uint8))]
    assert r.read_credits(crops,'active',0)[0]['value']=='0'
    assert r.read_credits(crops,'active',200)[0]['observed_at_ms']==200
    assert len(r.text.calls)==1
    crops[0]['credits'][0,0,0]=5
    assert r.read_credits(crops,'active',400)[0]['value']=='5'
    assert len(r.text.calls)==2


def test_buy_candidate_retains_detector_evidence_including_explicit_zero(tmp_path):
    class Detection:
        charges=0
        def model_dump(self):return dict(charges=0,total_blobs_detected=2)
    raw=ability_candidates({'ability_1':Detection(),'ability_2':None})
    assert raw['ability_1']['raw']['total_blobs_detected']==2
    m=HudInformation(LAYOUT,[],tmp_path,asset_id='v')
    f=m.observe(np.zeros((1080,1920,3),np.uint8),dict(video_ms=0,layout='preround',
        slots=[dict(abilities=raw)]))['slots'][0]['fields']
    assert f['ability_1_visible_marks']['value']==0
    assert f['ability_2_visible_marks']['value'] is None
    assert f['ability_1_resource']['value'] is None


def test_stability_resets_across_unknown_context_cut_and_requires_acceptance():
    s=ResourceStability(['credits']);key=('p','credits')
    assert s.observe(key,0,5,'r1') is None
    assert s.observe(key,200,5,'r1')['confirmed_ms']==200
    assert s.observe(key,400,3,'r1') is None
    result=s.observe(key,600,3,'r1')
    assert result['first_observed_ms']==400
    assert result['change']['time_interval_ms']==[200,400]
    assert s.observe(key,800,None,'r1') is None
    assert s.observe(key,1000,1,'r1') is None
    assert s.observe(key,1200,1,'r1')['change'] is None
    assert s.observe(key,1400,1,'r2') is None
    assert s.observe(key,1600,1,'r2',cut=True) is None
    assert s.observe(('p','health'),1800,5,'r2') is None


def test_assisted_merge_retains_conflict_and_never_relabels_vision():
    v={'value':3,'source':'video'};a={'value':2,'source':'rib'}
    result=merge_assisted(v,a,choose='assisted')
    assert result['visual']==v and result['assisted']==a and result['conflict']
    assert result['selected_source']=='assisted' and result['value']==2
    with pytest.raises(ValueError):merge_assisted(v,{'value':2})


def test_resource_evaluation_does_not_count_adjacent_frames_as_independent():
    obs=[];refs=[]
    for i in range(110):
        obs.append(dict(asset_id='v',video_ms=i*200,layout={'value':'active'},slots=[dict(slot_index=0,screen_side='left',
            fields={'armor':dict(value=0,crop={'image_sha256':'crop'})})]))
        refs.append(dict(asset_id='v',video_ms=i*200,slot_index=0,event_block='r1',labels={'armor':dict(
            readable=True,value=0,verified=True,reviewer_type='human',reviewer='x',label_source='human_video',crop_sha256='crop')}))
    m=evaluate_resources(obs,refs)['fields']['armor']['all']
    assert m['accuracy']==1 and m['coverage']==1 and m['accuracy_ci95'][0]<1
    assert m['independent_readable_points']==1 and not m['development_thresholds_met']
    refs[0]['labels']['armor'].update(readable=False,value=None)
    assert evaluate_resources(obs,refs)['fields']['armor']['all']['unreadable_output_rate']==1


def test_multifield_review_requires_explicit_human_confirmation_and_intact_evidence(tmp_path):
    from copy import deepcopy
    import cv2
    from src.vod_enrichment.hud_resource_review import prepare,import_reviews
    from src.vod_enrichment.hud_resource_run import FIELDS
    run=tmp_path/'run';run.mkdir()
    image=run/'card.png';cv2.imwrite(str(image),np.zeros((3,3,3),np.uint8))
    crop=dict(path=str(image),image_sha256=sha(image))
    row=dict(asset_id='fixture',video_ms=0,round_uid='270-m2:r1',layout={'value':'active'},
        source_group=dict(map_id='270-m2',round_num=1,split='development'),source_frame=dict(path=str(image)),
        slots=[dict(slot_index=0,screen_side='left',card=crop,crops={'card':crop},
            fields={n:dict(value=None,crop=crop,unknown_reason='fixture') for n in FIELDS})])
    clip=run/'clip.json';clip.write_text(json.dumps(dict(observations=[row])))
    (run/'observations.json').write_text(json.dumps(dict(clips=[dict(path=str(clip),sha256=sha(clip))])))
    batch=tmp_path/'batch';assert prepare(run,batch)['cards']==1
    incoming=read(batch/'review-manifest.json');reviewed=tmp_path/'reviewed.json'
    reviewed.write_text(json.dumps(incoming))
    with pytest.raises(ValueError,match='No human'):import_reviews(batch,reviewed,tmp_path/'import')
    s=incoming['samples'][0];s['review_status']='confirmed';s['reviewer']='fixture_human'
    s['labels']['armor'].update(verified=True,readable=True,value=0,validity='applicable')
    reviewed.write_text(json.dumps(incoming))
    assert import_reviews(batch,reviewed,tmp_path/'import')['cards']==1
    reference=read(tmp_path/'import/field-references.json')['references'][0]
    assert set(reference['labels'])=={'armor'}
    assert reference['labels']['armor']['label_source']=='human_video'
    changed=deepcopy(incoming);changed['samples'][0]['video_ms']=200
    reviewed.write_text(json.dumps(changed))
    with pytest.raises(ValueError,match='Protected'):import_reviews(batch,reviewed,tmp_path/'bad-import')


def test_scout_packet_excludes_reviewed_round_slots_and_audit_cannot_pass_without_labels(tmp_path):
    import cv2
    from src.vod_enrichment.hud_resource_run import FIELDS
    from src.vod_enrichment.hud_resource_review import prepare
    from src.vod_enrichment.hud_resource_audit import run as audit
    root=tmp_path/'run';root.mkdir()
    image=root/'card.png';cv2.imwrite(str(image),np.zeros((3,3,3),np.uint8))
    crop=dict(path=str(image),image_sha256=sha(image))
    fields={n:dict(value=None,crop=crop,unknown_reason='fixture') for n in FIELDS}
    slots=[dict(slot_index=i,agent='omen',screen_side='left',card=crop,crops={'card':crop},fields=fields) for i in range(2)]
    row=dict(asset_id='v',video_ms=0,round_uid='270-m2:r1',layout={'value':'active'},
        source_group=dict(map_id='270-m2',round_num=1,split='train'),source_frame=dict(path=str(image)),slots=slots)
    clip=root/'clip.json';clip.write_text(json.dumps(dict(observations=[row])))
    (root/'observations.json').write_text(json.dumps(dict(clips=[dict(clip_id='fixture',path=str(clip),sha256=sha(clip))])))
    refs=tmp_path/'refs.json';refs.write_text(json.dumps(dict(references=[dict(asset_id='v',event_block='270-m2:r1',slot_index=0)])))
    packet=tmp_path/'packet'
    assert prepare(root,packet,exclude_reference=refs)['cards']==1
    unit=read(packet/'review-manifest.json')['samples'][0]
    assert unit['slot_index']==1 and unit['agent']=='omen'
    assert all(label['verified'] is False for label in unit['labels'].values())
    assert audit(root)['slots']==2
    result=read(root/'resource-audit.json')
    assert not result['independent_acceptance']
    assert all(f['metrics'] is None and not f['default_changed'] for f in result['fields'].values())
