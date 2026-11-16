import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import ts from 'typescript';
const source=await readFile(new URL('../src/lib/enrichment.ts',import.meta.url),'utf8');
const {outputText}=ts.transpileModule(source,{compilerOptions:{module:ts.ModuleKind.ES2022,target:ts.ScriptTarget.ES2022}});
const {abilitySpatialState,visualSpatialSamples,filterAbilityObservations,abilityEvidence,actionAtEvidence,evidenceAtAction,abilityHref}=await import(`data:text/javascript;base64,${Buffer.from(outputText).toString('base64')}`);

const evidence={asset_id:'qa-vod',video_ms:10100,frame_ms:1000/30};
const sample={video_ms:10100,action_ms:100,alignment_error_ms:100,observation_error_ms:34,point:[13,87]};
const visual={id:'visual-1',kind:'point',coordinate_space:'plot_percent',map_asset_version:'qa-overview-v1',samples:[sample],evidence:[evidence],quality:{status:'candidate',method:'observed'},association:{status:'inferred',candidate_cast_ids:['cast-1'],reason:'test evidence'}};
const observation={id:'skill-1',cast_id:'cast-1',cast_action_ms:0,player_id:'1',ability_id:'shock-bolt',family:'projectile',evidence:[],visual_spatial:[],direction_rib:null,repeat_group_id:null,source_event_ids:['cast-1']};
const data={source:{asset_id:'qa-vod'},alignment:[
  {kind:'live',video_start_ms:10000,video_end_ms:12000,action_start_ms:0,action_end_ms:2000},
  {kind:'replay',video_start_ms:12000,video_end_ms:14000,action_start_ms:0,action_end_ms:2000},
  {kind:'live',video_start_ms:14000,video_end_ms:16000,action_start_ms:3000,action_end_ms:5000},
]};

test('plot percent samples retain the exact geometry without a RIB transform',()=>{
  assert.deepEqual(visualSpatialSamples(visual).map(s=>s.point),[[13,87]]);
  assert.deepEqual(visualSpatialSamples({...visual,coordinate_space:'rib'}),[]);
  assert.deepEqual(visualSpatialSamples({...visual,evidence:[]}),[]);
  assert.deepEqual(visualSpatialSamples({...visual,samples:[sample,{...sample,point:[Infinity,20]},{...sample,point:[20,-1]}]}),[sample]);
  assert.deepEqual(sample.point,[13,87]);
});

test('ambiguous visual markers never become an attributed observed result',()=>{
  assert.equal(abilitySpatialState({...observation,cast_pos_rib:{x:500,y:600}}),'unknown');
  assert.equal(abilitySpatialState({...observation,direction_rib:{dx:0,dy:1}}),'direction');
  assert.equal(abilitySpatialState({...observation,visual_spatial:[visual]}),'observed');
  for(const status of ['unknown','ambiguous'])assert.equal(abilitySpatialState({...observation,visual_spatial:[{...visual,association:{...visual.association,status}}]}),'candidate');
  assert.equal(abilitySpatialState({...observation,visual_spatial:[{...visual,quality:{status:'candidate',method:'inferred'}}]}),'candidate');
  assert.equal(abilitySpatialState({...observation,visual_spatial:[{...visual,quality:{status:'unknown',method:'observed'}}]}),'unknown');
});

test('filters combine while repeat groups preserve the member with visual evidence',()=>{
  const first={...observation,repeat_group_id:'group-1'},repeat={...first,id:'skill-2',cast_id:'cast-2',cast_action_ms:100,visual_spatial:[visual]};
  const opponent={...observation,id:'skill-3',player_id:'2',family:'point',cast_action_ms:50};
  const all=[repeat,opponent,first];
  assert.deepEqual(filterAbilityObservations(all,{unique:true}).map(o=>o.id),['skill-3','skill-2']);
  assert.deepEqual(filterAbilityObservations(all,{player:'1',family:'projectile',spatial:'observed',unique:true}).map(o=>o.id),['skill-2']);
  assert.deepEqual(filterAbilityObservations(all,{unique:false}).map(o=>o.id),['skill-1','skill-3','skill-2']);
  assert.deepEqual(all.map(o=>o.id),['skill-2','skill-3','skill-1']);
});

test('visual evidence takes priority and missing videos stay absent',()=>{
  const castEvidence={...evidence,video_ms:10000};
  assert.equal(abilityEvidence(observation),undefined);
  assert.equal(abilityEvidence({...observation,evidence:[castEvidence],visual_spatial:[visual]}),evidence);
  assert.equal(abilityEvidence({...observation,evidence:[castEvidence]}),castEvidence);
});

test('evidence and replay synchronization never cross pause/replay gaps or assets',()=>{
  assert.equal(actionAtEvidence(data,evidence),100);
  assert.equal(actionAtEvidence(data,{...evidence,video_ms:13000}),null);
  assert.equal(actionAtEvidence(data,{...evidence,video_ms:12000}),null);
  assert.equal(actionAtEvidence(data,{...evidence,video_ms:14000}),3000);
  assert.equal(actionAtEvidence(data,{...evidence,asset_id:'another'}),null);
  assert.equal(evidenceAtAction(data,2500,evidence),undefined);
  assert.equal(evidenceAtAction(data,2000,evidence),undefined);
  assert.equal(evidenceAtAction(data,3000,evidence).video_ms,14000);
  assert.equal(evidenceAtAction(data,100,{...evidence,asset_id:'another'}),undefined);
});

test('skill deep links keep stable IDs, source round, and negative buy-phase time',()=>{
  const url=new URL(abilityHref('270-m1',13,{id:'skill-1',cast_action_ms:-2100}),'http://localhost');
  assert.equal(url.searchParams.get('skill'),'skill-1');assert.equal(url.searchParams.get('map'),'270-m1');
  assert.equal(url.searchParams.get('round'),'13');assert.equal(url.searchParams.get('event_t'),'-2.1');
});
