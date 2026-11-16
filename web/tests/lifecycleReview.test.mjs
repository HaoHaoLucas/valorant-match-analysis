import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import ts from 'typescript';
const source=await readFile(new URL('../src/lib/lifecycleReview.ts',import.meta.url),'utf8');
const {outputText}=ts.transpileModule(source,{compilerOptions:{module:ts.ModuleKind.ES2022,target:ts.ScriptTarget.ES2022}});
const {parseLifecycleProposal,invalidateLifecycleBoundaries,lifecycleNeedsReview,boundaryEvidenceFrames}=await import(`data:text/javascript;base64,${Buffer.from(outputText).toString('base64')}`);
const quality={status:'candidate',method:'manual',score:0,time_error_ms:40,spatial_error_percent:null,reason:'fixture'};
const before={asset_id:'qa-vod',video_ms:1000,frame_ms:20},after={...before,video_ms:1020};
const original={id:'smoke-1',category:'smoke',player_id:'p1',ability_id:'dark-cover',cast_id:'cast-1',geometry_frames:[],evidence:[before],quality,active_intervals:[],possible_active_intervals:[]};
const data={map_id:'270-m1',round_num:2,generation:'generation-1',revision:3,source:{asset_id:'qa-vod'}};
function proposal(){
  const record={...structuredClone(original),evidence:[before,after],alignment_version:'alignment-1',activation_state:'active',lifecycle_quality:quality,
    active_intervals:[{start_ms:100,end_ms:200}],possible_active_intervals:[{start_ms:80,end_ms:220}],
    lifecycle_events:[{id:'open',kind:'activation_start',window:{earliest_ms:60,latest_ms:100},video_window_ms:{earliest_ms:1000,latest_ms:1020},alignment_error_ms:20,observation_error_ms:20,evidence:[before,after],quality}]};
  return structuredClone({version:'obstruction-boundary-review-1',submit_to:'/api/maps/270-m1/rounds/2/enrichment/corrections',record,correction:{operation:'upsert',collection:'utility_instances',record_id:'smoke-1',record:structuredClone(record),generation:'generation-1',expected_revision:3,note:'Reviewed native source'}});
}
const parse=(value,current=original)=>parseLifecycleProposal(JSON.stringify(value),data,current);

test('compiler proposal imports lifecycle fields and source span evidence without changing identity or geometry',()=>{
  const value=proposal(),beforeCurrent=structuredClone(original),result=parse(value);
  assert.deepEqual(result.record.active_intervals,[{start_ms:100,end_ms:200}]);
  assert.deepEqual(result.record.evidence,[before,after]);
  assert.equal(result.record.player_id,'p1');assert.equal(result.record.cast_id,'cast-1');
  assert.deepEqual(original,beforeCurrent);assert.deepEqual(result.binding,{generation:'generation-1',revision:3});
  assert.equal(result.note,'Reviewed native source');
});
test('map, round, generation, revision, and instance mismatches are rejected',()=>{
  const variants=[v=>v.submit_to='/api/maps/271-m1/rounds/2/enrichment/corrections',v=>v.submit_to='/api/maps/270-m1/rounds/3/enrichment/corrections',v=>v.map_id='271-m1',v=>v.round_num=3,
    v=>v.correction.generation='old',v=>v.correction.expected_revision=2,v=>v.correction.record_id='smoke-2',v=>v.record_id='smoke-2'];
  for(const modify of variants){const value=proposal();modify(value);assert.throws(()=>parse(value));}
});
test('contradictory record copies, another source, geometry drift, and claimed independent precision fail closed',()=>{
  let value=proposal();value.record.active_intervals=[];assert.throws(()=>parse(value),/不一致/);
  value=proposal();value.record.lifecycle_events[0].evidence[0].asset_id='another';value.correction.record=structuredClone(value.record);assert.throws(()=>parse(value),/源视频/);
  value=proposal();value.record.geometry_frames=[{}];value.correction.record=structuredClone(value.record);assert.throws(()=>parse(value),/几何/);
  value=proposal();value.record.lifecycle_quality={...quality,status:'confirmed'};value.correction.record=structuredClone(value.record);assert.throws(()=>parse(value),/精度验收/);
});
test('possible-only compiler corrections remain unknown activation and incomplete proposals cannot be imported',()=>{
  const value=proposal();value.record.active_intervals=[];value.record.activation_state='unknown';value.correction.record=structuredClone(value.record);
  const result=parse(value);assert.deepEqual(result.record.active_intervals,[]);assert.equal(result.record.activation_state,'unknown');assert.equal(result.record.possible_active_intervals.length,1);
  value.correction=null;assert.throws(()=>parse(value),/尚无可提交/);
});
test('editing one boundary removes stale intervals, mapping and error assertions while retaining source evidence',()=>{
  const current=parse(proposal()).record;
  current.lifecycle_events.push({...structuredClone(current.lifecycle_events[0]),id:'close',kind:'activation_end'});
  const events=current.lifecycle_events.map(e=>e.id==='open'?{...e,window:{earliest_ms:50,latest_ms:90}}:e);
  const changed=invalidateLifecycleBoundaries(current,events,['open']);
  assert.deepEqual(changed.active_intervals,[]);assert.deepEqual(changed.possible_active_intervals,[]);assert.equal(changed.activation_state,'unknown');assert.equal(changed.alignment_version,null);
  assert.equal(changed.lifecycle_events[0].video_window_ms,null);assert.equal(changed.lifecycle_events[0].alignment_error_ms,null);assert.equal(changed.lifecycle_events[0].observation_error_ms,null);assert.equal(changed.lifecycle_events[0].quality.time_error_ms,null);
  assert.equal(changed.lifecycle_events[0].quality.status,'unknown');assert.deepEqual(changed.lifecycle_events[0].evidence,[before,after]);
  assert.equal(changed.lifecycle_events[1].alignment_error_ms,20);assert.equal(changed.lifecycle_quality.status,'unknown');assert.equal(changed.quality.time_error_ms,null);assert.ok(lifecycleNeedsReview(changed));
  assert.equal(current.active_intervals.length,1);
});
test('removing a boundary invalidates activation even when no changed event survives',()=>{
  const current=parse(proposal()).record,changed=invalidateLifecycleBoundaries(current,[],['open']);
  assert.ok(lifecycleNeedsReview(changed));assert.deepEqual(changed.lifecycle_events,[]);assert.deepEqual(changed.active_intervals,[]);
});
test('boundary frame labels use source order without manufacturing paired evidence',()=>{
  assert.deepEqual(boundaryEvidenceFrames({evidence:[after,before]}).map(r=>[r.label,r.evidence.video_ms]),[['前帧',1000],['后帧',1020]]);
  assert.deepEqual(boundaryEvidenceFrames({evidence:[before]}).map(r=>r.label),['证据帧']);
  assert.deepEqual(boundaryEvidenceFrames({evidence:[]}),[]);
});

test('source activity and assistant provenance survive proposal import; changed boundaries invalidate the old mapped spans',()=>{
  const value=proposal();
  value.record.source_active_spans=[{video_start_ms:1000,video_end_ms:1020,action_start_ms:100,action_end_ms:120,
    alignment_error_ms:1500,evidence:[before,after],reviewer:'assistant fixture',reviewer_type:'assistant_visual_review',reference_id:'ref1',note:'native source fixture',quality}];
  value.correction.record=structuredClone(value.record);
  const imported=parse(value).record;
  assert.deepEqual(imported.source_active_spans,value.record.source_active_spans);
  assert.deepEqual(invalidateLifecycleBoundaries(imported,[],[]).source_active_spans,[]);
  value.record.source_active_spans[0].evidence=[{...before,video_ms:500}];value.correction.record=structuredClone(value.record);
  assert.throws(()=>parse(value),/端点/);
});
