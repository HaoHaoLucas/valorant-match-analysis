import copy,json
import pytest
from src.vod_enrichment import store
from src.vod_enrichment.schema import Correction
from src.vod_enrichment.omen_positions import stationary_runs,search_windows
from src.vod_enrichment.alignment import Segment

def point():
 return {'id':'pos1','kind':'point','map_asset_version':'rib-overview-v1','samples':[{'video_ms':1000,'point':[20,30]}],
 'evidence':[{'asset_id':'native','video_ms':1000,'frame_ms':16.7}],
 'quality':{'status':'candidate','method':'observed','score':.8},
 'association':{'status':'unknown','candidate_cast_ids':[],'reason':'source only'}}

def test_position_layer_correction_restart_conflict_and_undo(tmp_path):
 store.write_automatic({'map_id':'270-m1','round_num':1,'generation':'a'},tmp_path)
 d=store.round_dir('270-m1',1,tmp_path);base=json.loads((d/'automatic.json').read_text())
 overlay={'map_id':'270-m1','round_num':1,'version':'v1','fingerprint':'f1','base_digest':store.digest(base),'smoke_position_candidates':[point()]}
 store.write_positions('270-m1',1,overlay,tmp_path)
 data,h=store.load('270-m1',1,tmp_path);r=copy.deepcopy(data['smoke_position_candidates'][0]);r['quality']['method']='manual';r['samples'][0]['point']=[21,31]
 c=Correction(expected_revision=0,generation=data['generation'],operation='upsert',collection='smoke_position_candidates',record_id='pos1',record=r,note='source review')
 store.append_correction('270-m1',1,c,tmp_path)
 journal=(d/'corrections.jsonl').read_bytes();overlay['fingerprint']='f2';store.write_positions('270-m1',1,overlay,tmp_path)
 data,h=store.load('270-m1',1,tmp_path)
 assert data['smoke_position_candidates'][0]['samples'][0]['point']==[21,31]
 assert (d/'corrections.jsonl').read_bytes()==journal
 with pytest.raises(store.ConflictError):store.append_correction('270-m1',1,c,tmp_path)
 undo=Correction(expected_revision=1,generation=data['generation'],operation='revert',revert_revision=1,note='undo')
 data,_=store.append_correction('270-m1',1,undo,tmp_path)
 assert data['smoke_position_candidates'][0]['samples'][0]['point']==[20,30]
 store.write_automatic({'map_id':'270-m1','round_num':1,'generation':'b'},tmp_path)
 data,_=store.load('270-m1',1,tmp_path)
 assert data['coverage']['positions_stage']=='stale' and not data['smoke_position_candidates']

def test_local_stability_rejects_flight_and_does_not_bridge_occlusion():
 def f(t,x,live=True):return {'video_ms':t,'live':live,'hits':[{'x':x,'y':10,'colour':'red','score':.8}]}
 assert len(stationary_runs([f(0,10),f(200,11),f(400,10)]))==1
 assert not stationary_runs([f(0,10),f(200,20),f(400,30)])
 assert not stationary_runs([f(0,10),f(200,10,False),f(400,10)])

def test_window_union_respects_segments_and_no_extrapolation():
 segs=[Segment(1000,21000,0,20000,1500),Segment(30000,40000,30000,40000,1500)]
 windows=search_windows([{'action_ms':5000},{'action_ms':6000},{'action_ms':25000}],segs)
 assert windows==[(0,2500,18500)]


def test_position_merge_alias_and_undo_preserve_two_distinct_casts(tmp_path):
 store.write_automatic({'map_id':'270-m1','round_num':1,'generation':'a'},tmp_path)
 d=store.round_dir('270-m1',1,tmp_path);base=json.loads((d/'automatic.json').read_text())
 a=point();b=copy.deepcopy(a);b['id']='pos2';b['samples'][0]['video_ms']=1200
 overlay={'map_id':'270-m1','round_num':1,'version':'v1','fingerprint':'f1','base_digest':store.digest(base),'smoke_position_candidates':[a,b]}
 store.write_positions('270-m1',1,overlay,tmp_path)
 current,h=store.load('270-m1',1,tmp_path);assert len(current['smoke_position_candidates'])==2
 merged=copy.deepcopy(current['smoke_position_candidates'][0]);merged['legacy_ids']=['pos2'];merged['quality']['method']='manual'
 c=Correction(expected_revision=0,generation=current['generation'],operation='upsert',collection='smoke_position_candidates',record_id='pos1',record=merged,note='source verified duplicate')
 result,h=store.append_correction('270-m1',1,c,tmp_path);assert len(result['smoke_position_candidates'])==1
 store.write_positions('270-m1',1,overlay,tmp_path);again,h=store.load('270-m1',1,tmp_path);assert len(again['smoke_position_candidates'])==1
 result,_=store.append_correction('270-m1',1,Correction(expected_revision=1,generation=again['generation'],operation='revert',revert_revision=1,note='undo merge'),tmp_path)
 assert len(result['smoke_position_candidates'])==2


def test_position_api_rejects_cross_round_and_conflicting_players():
 from src.api.enrichment import _validate_cast
 from src.vod_enrichment.schema import SmokePositionCandidate
 ctx={'players':[], 'casts':[{'id':'one','player_id':'p1','ability_id':'dark-cover'}, {'id':'two','player_id':'p2','ability_id':'dark-cover'}]}
 row=SmokePositionCandidate.model_validate(point()).model_dump(mode='json')
 row['association'].update(status='reviewed',candidate_cast_ids=['one','two'])
 with pytest.raises(ValueError,match='consistent player'):_validate_cast(row,ctx)
 row['association'].update(status='unknown',candidate_cast_ids=['other-round'])
 with pytest.raises(ValueError,match='contradicts'):_validate_cast(row,ctx)
 row['association'].update(status='unknown',candidate_cast_ids=['one','two']);_validate_cast(row,ctx)


def test_failed_duplicate_position_publication_does_not_replace_file(tmp_path):
 store.write_automatic({'map_id':'270-m1','round_num':1,'generation':'a'},tmp_path)
 d=store.round_dir('270-m1',1,tmp_path);base=json.loads((d/'automatic.json').read_text())
 overlay={'map_id':'270-m1','round_num':1,'version':'v1','fingerprint':'f1','base_digest':store.digest(base),'smoke_position_candidates':[point()]}
 store.write_positions('270-m1',1,overlay,tmp_path);before=(d/'smoke-positions.json').read_bytes()
 overlay['smoke_position_candidates']=[point(),point()]
 with pytest.raises(ValueError):store.write_positions('270-m1',1,overlay,tmp_path)
 assert (d/'smoke-positions.json').read_bytes()==before

def test_published_provisional_time_is_suppressed_after_position_edit(tmp_path):
 from src.vod_enrichment.omen_provisional_timing import for_payload,VERSION
 from src.vod_enrichment.store import atomic_json,digest
 parameters={'maps':{}}
 atomic_json(tmp_path/'reports/omen-distance.json',parameters)
 row={'map_id':'270-m1','round_num':1,'status':'provisional','generation':'pos-v1','revision':4,'predictions':[{'position_id':'pos1'}]}
 atomic_json(tmp_path/'reports/omen-provisional-timing.json',{'parameter_digest':digest(parameters),'version':VERSION,'formula':'historical','rows':[row]})
 payload={'map_id':'270-m1','round_num':1,'generation':'pos-v1','revision':4}
 assert len(for_payload(payload,tmp_path)['rows'])==1
 assert for_payload(payload|{'revision':5},tmp_path)=={'status':'stale','version':VERSION,'rows':[],'formula':'historical','total_error_ms':None}
 atomic_json(tmp_path/'reports/omen-distance.json',{'maps':{'changed':True}})
 assert for_payload(payload,tmp_path)['rows']==[]


def test_upstream_center_change_retains_manual_with_explicit_review_conflict(tmp_path):
 store.write_automatic({'map_id':'270-m1','round_num':1,'generation':'a'},tmp_path)
 d=store.round_dir('270-m1',1,tmp_path);base=json.loads((d/'automatic.json').read_text())
 overlay={'map_id':'270-m1','round_num':1,'version':'v1','fingerprint':'f1','base_digest':store.digest(base),'smoke_position_candidates':[point()]}
 store.write_positions('270-m1',1,overlay,tmp_path);data,_=store.load('270-m1',1,tmp_path)
 record=copy.deepcopy(data['smoke_position_candidates'][0]);record['quality']['method']='manual';record['samples'][0]['point']=[21,31]
 store.append_correction('270-m1',1,Correction(expected_revision=0,generation=data['generation'],operation='upsert',collection='smoke_position_candidates',record_id='pos1',record=record,note='review'),tmp_path)
 journal=(d/'corrections.jsonl').read_bytes()
 overlay['fingerprint']='f2';overlay['smoke_position_candidates'][0]['samples'][0]['point']=[24,32]
 overlay['smoke_position_candidates'][0]['legacy_ids']=['body-new-source-id']
 store.write_positions('270-m1',1,overlay,tmp_path);data,_=store.load('270-m1',1,tmp_path)
 assert data['smoke_position_candidates'][0]['samples'][0]['point']==[21,31]
 assert any(c['kind']=='position_input_changed' for c in data['coverage']['review_conflicts'])
 assert 'body-new-source-id' in data['smoke_position_candidates'][0]['legacy_ids']
 assert (d/'corrections.jsonl').read_bytes()==journal
