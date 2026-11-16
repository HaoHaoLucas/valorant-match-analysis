"""Omen publication: real layer composition, stable aliases and resume order."""
import copy

import pytest

from src.vod_enrichment import omen_smoke as smoke, store, utility_workflow as workflow
from src.vod_enrichment.schema import Correction, RoundData


def layers():
    ev={'asset_id':'native-test','video_ms':1200,'frame_ms':1000/60}
    quality={'status':'candidate','method':'inferred','score':.7}
    frame={'action_ms':200,'valid_until_ms':400,'geometry':{'kind':'circle','center':[50,50],'radius':3},
           'evidence':ev,'quality':quality}
    items=[{'id':uid,'category':'smoke','geometry_frames':[copy.deepcopy(frame)],'evidence':[ev],
            'quality':quality,'active_intervals':[]} for uid in ('stable','fragment')]
    automatic=RoundData(map_id='270-m1',round_num=2,generation='initial',source={'asset_id':'native-test'},
        alignment=[{'kind':'live','video_start_ms':1000,'video_end_ms':3000,
                    'action_start_ms':0,'action_end_ms':2000,'error_ms':40}]).model_dump(mode='json')
    visual={'map_id':'270-m1','round_num':2,'version':'utility-pipeline-3','fingerprint':'scan',
            'base_digest':store.digest(automatic),'utility_instances':items,'id_aliases':{'older':'fragment'}}
    owners={'map_id':'270-m1','round_num':2,'version':'owners','fingerprint':'scan',
            'base_digest':store.digest(store._visual_overlay(automatic,visual)),'updates':{}}
    path={'id':'omen-flight-test','association':{'status':'inferred'},'evidence':[ev],'samples':[{}]}
    flight={'fingerprint':'flight','records':[path], 'diagnostics':[{'id':path['id'],
         'candidates':[{'cast_id':'cast-1','player_id':'1','retained':True,'reasons':['native path'] }]}]}
    endpoint={'status':'observed','path_id':path['id'],'identity':{'player_id':'1','cast_id':'cast-1'},
              'geometry_frames':[frame], 'observed_intervals':[{'start_ms':200,'end_ms':400}],
              'evidence':[ev],'arrival':{'video_window_ms':[1100,1117]},
              'appearance_video_window_ms':{'earliest_ms':1183,'latest_ms':1200}}
    endpoints={'fingerprint':'endpoint','flight_fingerprint':'flight','records':[endpoint],
               'alignment_version':store.digest(automatic['alignment'])}
    return automatic,visual,owners,flight,endpoints


def test_duplicate_visuals_collapse_and_legacy_manual_edit_survives_rerun_and_undo(tmp_path):
    automatic,visual,owners,flight,endpoints=layers()
    store.write_automatic(automatic,tmp_path)
    store.write_visual('270-m1',2,visual,tmp_path)
    store.write_attribution('270-m1',2,owners,tmp_path)
    before,_=store.load('270-m1',2,tmp_path)
    manual=copy.deepcopy(next(u for u in before['utility_instances'] if u['id']=='fragment'))
    manual['quality'].update(method='manual',reason='Human geometry review')
    manual['geometry_frames'][0]['geometry']['center']=[50.2,50.1]
    store.append_correction('270-m1',2,Correction(expected_revision=0,generation=before['generation'],
        operation='upsert',collection='utility_instances',record_id='fragment',record=manual,note='Keep manual geometry'),tmp_path)
    directory=store.round_dir('270-m1',2,tmp_path)
    journal_before=(directory/'corrections.jsonl').read_bytes()
    refined,attributed=smoke.prepare(automatic,visual,owners,flight,endpoints)
    assert [u['id'] for u in refined['utility_instances']]==['stable']
    assert refined['id_aliases']=={'older':'fragment','fragment':'stable'}
    assert refined['utility_instances'][0]['legacy_ids']==['fragment']
    assert set(attributed['updates'])=={'stable'}
    store.write_visual_attribution('270-m1',2,refined,attributed,store.digest(visual),store.digest(owners),tmp_path)
    current,history=store.load('270-m1',2,tmp_path)
    assert len(current['utility_instances'])==1
    assert current['utility_instances'][0]['id']=='stable'
    assert current['utility_instances'][0]['geometry_frames'][0]['geometry']['center']==[50.2,50.1]
    assert (directory/'corrections.jsonl').read_bytes()==journal_before
    again,owners_again=smoke.prepare(automatic,refined,attributed,flight,endpoints)
    assert again==refined and owners_again==attributed
    undone,_=store.append_correction('270-m1',2,Correction(expected_revision=len(history),generation=current['generation'],
        operation='revert',revert_revision=1,note='Undo geometry review'),tmp_path)
    assert undone['utility_instances'][0]['player_id']=='1'
    assert undone['utility_instances'][0]['geometry_frames'][0]['geometry']['center']==[50,50]
    assert undone['utility_instances'][0]['active_intervals']==[]


def test_competing_arrivals_and_independent_lifecycle_are_not_merged():
    automatic,visual,owners,flight,endpoints=layers()
    other=copy.deepcopy(endpoints['records'][0]);other['path_id']='omen-flight-other'
    endpoints['records'].append(other)
    flight['records'].append({**flight['records'][0],'id':other['path_id']})
    refined,attributed=smoke.prepare(automatic,visual,owners,flight,endpoints)
    assert len(refined['utility_instances'])==2 and not attributed['updates']
    assert len(refined['coverage']['omen_smoke_recovery']['conflicts'])==2
    automatic,visual,owners,flight,endpoints=layers()
    visual['utility_instances'][1]['active_intervals']=[{'start_ms':200,'end_ms':300}]
    owners['base_digest']=store.digest(store._visual_overlay(automatic,visual))
    refined,attributed=smoke.prepare(automatic,visual,owners,flight,endpoints)
    assert len(refined['utility_instances'])==2 and not attributed['updates']


def test_moving_track_is_not_merged_when_only_one_frame_matches():
    _,visual,_,_,endpoints=layers()
    moving=copy.deepcopy(visual['utility_instances'][0])
    moved=copy.deepcopy(moving['geometry_frames'][0]);moved['geometry']['center']=[70,70]
    moved['evidence']['video_ms']=5000
    moving['geometry_frames'].append(moved)
    assert smoke.matching_smokes(endpoints['records'][0],[moving])==[]


def test_omen_only_resume_orders_stages_without_rerunning_other_detectors(tmp_path,monkeypatch):
    calls=[]
    directory=store.round_dir('270-m1',2,tmp_path)
    store.atomic_json(directory/'visual.json',{'version':workflow.utility_pipeline.VERSION})
    def stage(name):
        def run(*args,**kwargs):calls.append(name);return {'status':'cached'}
        return run
    for module,name in [(workflow.utility_pipeline,'utility'),(workflow.smoke_stationary,'stationary'),
                         (workflow.omen_flight,'flight'),(workflow.omen_smoke,'footprint'),(workflow.skill_events,'skills'),
                         (workflow.omen_positions,'positions')]:
        monkeypatch.setattr(module,'process_round',stage(name))
    workflow.process_round({'map_id':'270-m1','role':'calibration'},{'round_num':2},tmp_path,omen_only=True)
    assert calls==['flight','footprint','skills','positions']
    with pytest.raises(ValueError,match='held-out'):
        workflow.process_round({'map_id':'272-m1','role':'holdout'},{'round_num':2},tmp_path,omen_only=True)
    assert calls==['flight','footprint','skills','positions']
