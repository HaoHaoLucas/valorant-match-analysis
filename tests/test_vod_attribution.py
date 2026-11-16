import copy
import json
import numpy as np
import pytest

from src.vod_enrichment.attribution import match_records
from src.vod_enrichment.attribution_features import resolve_colours, shape_features
from src.vod_enrichment.schema import Correction
from src.vod_enrichment import store

EV={'asset_id':'video1','video_ms':1000,'frame_ms':16.68}
Q={'status':'candidate','method':'observed','score':.5}
CONFIG={'video':{'asset_id':'video1','fps':60},'minimap':{'rect':[0,0,400,400]}}


def visual(uid='v1',category='smoke',center=(20,20),start=1000):
    shape={'kind':'circle','center':center,'radius':3} if category=='smoke' else {'kind':'polyline','points':[[10,20],[50,30]]}
    return {'id':uid,'category':category,'player_id':None,'ability_id':None,'cast_id':None,
            'active_intervals':[],'observed_intervals':[{'start_ms':start,'end_ms':start+1500}],
            'geometry_frames':[{'action_ms':start,'valid_until_ms':start+1500,'geometry':shape,'evidence':EV,'quality':Q}],
            'evidence':[EV],'quality':Q}


def base(*items):
    return {'map_id':'270-m1','round_num':1,'generation':'scan-v1','ultimate_timeline':[],
            'utility_instances':list(items or [visual()])}


def cast(cid='c1',pid='1',ability='dark-cover',at=0):
    return {'id':cid,'player_id':pid,'ability_id':ability,'action_ms':at,
            'category':'wall' if ability=='toxic-screen' else 'smoke'}


def ctx(*casts):
    return {'players':[{'player_id':'1','team':'A'},{'player_id':'2','team':'B'},{'player_id':'3','team':'A'}],
            'casts':list(casts or [cast()])}


def extracted(items,colour='teal',accepted=True,flip=False):
    a,b=('red','teal') if flip else ('teal','red')
    votes={'hud':{'A':[a]*6,'B':[b]*6},'minimap':{'A':[a]*3,'B':[b]*3}}
    return {'colour_samples':[{'votes':votes}], 'records':{
        item['id']:[{'video_ms':t,'action_ms':t,'accepted':accepted,'colours':{colour:.8},'dark_disc':True}
                    for t in (1000,1500)] for item in items}}


def test_opposing_omen_and_side_swap_use_calibrated_team_not_fixed_ab():
    b=base();before=copy.deepcopy(b);c=ctx(cast(),cast('c2','2'))
    result,palette=match_records(b,c,extracted(b['utility_instances']),CONFIG)
    assert palette['status']=='calibrated' and result['v1']['player_id']=='1'
    swapped,_=match_records(b,c,extracted(b['utility_instances'],flip=True),CONFIG)
    assert swapped['v1']['player_id']=='2'
    assert b==before and c['casts'][0]['action_ms']==0


def test_same_owner_multiple_casts_resolve_player_without_inventing_cast():
    b=base();result,_=match_records(b,ctx(cast(),cast('c2','1',at=500)),extracted(b['utility_instances']),CONFIG)
    assert result['v1']['player_id']=='1' and result['v1']['cast_id'] is None
    assert len(result['v1']['attribution']['candidates'])==2


def test_different_players_remain_ambiguous_despite_nearer_cast():
    b=base();result,_=match_records(b,ctx(cast(at=900),cast('c2','3',ability='poison-cloud',at=-9000)),extracted(b['utility_instances']),CONFIG)
    assert result['v1']['attribution']['status']=='ambiguous'
    assert result['v1']['player_id'] is None


def test_prebuy_wall_reappears_without_new_cast_or_activation():
    b=base(visual(category='wall',start=60000));c=ctx(cast(ability='toxic-screen',at=-160000))
    result,_=match_records(b,c,extracted(b['utility_instances']),CONFIG)
    assert result['v1']['cast_id']=='c1'
    assert b['utility_instances'][0]['active_intervals']==[]
    assert 'active_intervals' not in result['v1']


def test_unique_agent_does_not_assign_rejected_portrait_or_unknown_palette():
    b=base();x=extracted(b['utility_instances'],accepted=False)
    assert match_records(b,ctx(),x,CONFIG)[0]['v1']['player_id'] is None


def test_wall_endpoint_disc_and_accumulated_neighbour_colour_are_not_smoke_evidence():
    b=base();x=extracted(b['utility_instances'])
    for sample in x['records']['v1']:
        sample.update(kind='circle',dark_disc=True,core_std=18,radial_support=.9)
    assert match_records(b,ctx(),x,CONFIG)[0]['v1']['player_id'] is None
    for sample in x['records']['v1']:
        sample.update(core_std=3,colours={'red':.08})
    x['records']['v1']*=10
    assert match_records(b,ctx(),x,CONFIG)[0]['v1']['player_id'] is None
    x=extracted(b['utility_instances']);x['colour_samples']=[]
    assert match_records(b,ctx(),x,CONFIG)[0]['v1']['player_id'] is None


def test_conflicting_smoke_destinations_abstain_and_wall_fragments_group():
    b=base(visual('a',center=(10,10)),visual('b',center=(80,80)))
    result,_=match_records(b,ctx(),extracted(b['utility_instances']),CONFIG)
    assert all(r['attribution']['status']=='ambiguous' and r['cast_id'] is None for r in result.values())
    b=base(visual('a',category='wall'),visual('b',category='wall'))
    result,_=match_records(b,ctx(cast(ability='toxic-screen')),extracted(b['utility_instances']),CONFIG)
    assert len({r['attribution']['group_id'] for r in result.values()})==1


def test_native_static_circles_and_portrait_exclusions():
    frame=np.full((400,400,3),160,np.uint8)
    config={'rect':[0,0,400,400],'homography':[[.25,0,0],[0,.25,0],[0,0,1]]}
    shape={'kind':'circle','center':[50,50],'radius':4}
    import cv2
    cv2.circle(frame,(200,200),16,(40,40,40),-1)
    empty=np.zeros((400,400),bool)
    assert shape_features(frame,shape,config,[],empty)['accepted']
    assert not shape_features(frame,shape,config,[(200,200,'A')],empty)['accepted']
    assert not shape_features(frame,shape,config,[],np.ones_like(empty))['accepted']


def overlay_for(raw,pid='1'):
    item=raw['utility_instances'][0]
    return {'map_id':'270-m1','round_num':1,'version':'test-v1','base_digest':store.digest(raw),
            'updates':{item['id']:{'player_id':pid,'ability_id':'dark-cover','cast_id':'c1',
              'attribution':{'status':'inferred','method':'rule','group_id':'cast-c1','candidates':[],
                             'evidence':[EV],'reason':'test evidence','features':{}}}}}


def test_overlay_order_staleness_and_manual_retention(tmp_path):
    store.write_automatic(base(),tmp_path)
    directory=store.round_dir('270-m1',1,tmp_path)
    raw=json.loads((directory/'automatic.json').read_text())
    store.write_attribution('270-m1',1,overlay_for(raw),tmp_path)
    value,_=store.load('270-m1',1,tmp_path)
    assert value['generation']!='scan-v1'
    assert value['utility_instances'][0]['active_intervals']==[]
    manual=copy.deepcopy(value['utility_instances'][0]);manual['player_id']='2';manual['cast_id']=None
    manual['quality']['method']='manual';manual['attribution'].update(status='reviewed',method='manual')
    stale=Correction(expected_revision=0,generation='scan-v1',operation='upsert',collection='utility_instances',record_id='v1',record=manual,note='Reviewed owner')
    with pytest.raises(store.ConflictError):store.append_correction('270-m1',1,stale,tmp_path)
    valid=stale.model_copy(update={'generation':value['generation']})
    store.append_correction('270-m1',1,valid,tmp_path)
    store.write_attribution('270-m1',1,overlay_for(raw),tmp_path)
    assert store.load('270-m1',1,tmp_path)[0]['utility_instances'][0]['player_id']=='2'
    newer=base();newer['generation']='scan-v2';store.write_automatic(newer,tmp_path)
    value,history=store.load('270-m1',1,tmp_path)
    assert value['coverage']['attribution_stage']=='stale' and value['utility_instances'][0]['player_id']=='2'
    undo=Correction(expected_revision=1,generation=value['generation'],operation='revert',revert_revision=1,note='Undo owner')
    assert store.append_correction('270-m1',1,undo,tmp_path)[0]['utility_instances'][0]['player_id'] is None


def test_invalid_overlay_cannot_replace_valid_publication(tmp_path):
    store.write_automatic(base(),tmp_path);directory=store.round_dir('270-m1',1,tmp_path)
    raw=json.loads((directory/'automatic.json').read_text());overlay=overlay_for(raw)
    overlay['updates']['v1']['active_intervals']=[{'start_ms':0,'end_ms':1000}]
    with pytest.raises(ValueError,match='activation'):store.write_attribution('270-m1',1,overlay,tmp_path)
    assert not (directory/'attribution.json').exists()


def test_group_review_is_atomic_preserves_geometry_and_can_be_undone(tmp_path):
    raw=base(visual('a',category='wall'),visual('b',category='wall'))
    store.write_automatic(raw,tmp_path);directory=store.round_dir('270-m1',1,tmp_path)
    raw=json.loads((directory/'automatic.json').read_text())
    overlay=overlay_for(raw);patch=copy.deepcopy(overlay['updates']['a']);patch['ability_id']='toxic-screen'
    overlay['updates']={'a':copy.deepcopy(patch),'b':copy.deepcopy(patch)}
    store.write_attribution('270-m1',1,overlay,tmp_path)
    before,_=store.load('270-m1',1,tmp_path);manual=copy.deepcopy(before['utility_instances'][0])
    manual.update(player_id=None,ability_id=None,cast_id=None);manual['quality']['method']='manual'
    manual['attribution'].update(status='unknown',method='manual')
    change=Correction(expected_revision=0,generation=before['generation'],operation='upsert',
        collection='utility_instances',record_id='a',record=manual,note='Both fragments cannot be assigned',attribution_group_id='cast-c1')
    after,history=store.append_correction('270-m1',1,change,tmp_path)
    assert all(u['player_id'] is None for u in after['utility_instances'])
    other=next(u for u in after['utility_instances'] if u['id']=='b')
    assert other['geometry_frames']==before['utility_instances'][1]['geometry_frames']
    assert sorted(history[0]['attribution_record_ids'])==['a','b']
    store.write_attribution('270-m1',1,overlay,tmp_path)
    assert all(u['player_id'] is None for u in store.load('270-m1',1,tmp_path)[0]['utility_instances'])
    undo=Correction(expected_revision=1,generation=after['generation'],operation='revert',revert_revision=1,note='Undo group review')
    assert all(u['player_id']=='1' for u in store.append_correction('270-m1',1,undo,tmp_path)[0]['utility_instances'])


def test_reference_comparison_requires_visual_geometry_and_exposes_disagreement():
    from src.vod_enrichment.attribution_compare_reference import compare
    ref={'reference_readable':True,'reference_geometry':{'kind':'circle','center':[50,50],'radius':4},
         'reference_action_ms':1200,'kind':'smoke','reference_player_id':'1','ability_id':'dark-cover'}
    row=visual('reference-match',center=(50,50));row.update(player_id='1',ability_id='dark-cover',attribution={'status':'inferred'})
    assert compare(ref,{'utility_instances':[row]})['result']=='correct'
    cue=copy.deepcopy(row);cue['geometry_frames']=[]
    assert compare(ref,{'utility_instances':[cue]})['result']=='unknown'
    row['player_id']='2';value=compare(ref,{'utility_instances':[row]})
    assert value['result']=='unknown' and value['disagreement_requires_review']
