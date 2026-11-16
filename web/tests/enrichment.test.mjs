import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import ts from 'typescript';
const source=await readFile(new URL('../src/lib/enrichment.ts',import.meta.url),'utf8');
const {outputText}=ts.transpileModule(source,{compilerOptions:{module:ts.ModuleKind.ES2022,target:ts.ScriptTarget.ES2022}});
const {ultAt,geometryAt,visiblePositions,translateShape,utilityTiming,attributionCounts,observedGeometryAt,manualOwnership,groupUtilityTracks,intervalStateAt,boundaryText,qualityTier,reviewHref,omenFlightDetails,smokeTimingDisplay}=await import(`data:text/javascript;base64,${Buffer.from(outputText).toString('base64')}`);
const quality={status:'candidate'};

test('mechanism intervals preserve unknown geometry gaps and never mutate manual records',()=>{
  const item={id:'smoke',active_intervals:[],possible_active_intervals:[],geometry_frames:[
    {action_ms:100,valid_until_ms:200},{action_ms:500,valid_until_ms:600}]};
  const original=structuredClone(item);
  const data={smoke_timing:{instances:[{utility_ids:['smoke'],predictions:[{start:[0,50],end:[650,700]}]}]}};
  const shown=smokeTimingDisplay(item,data);
  assert.deepEqual(shown.possible_active_intervals,[{start_ms:100,end_ms:200},{start_ms:500,end_ms:600}]);
  assert.equal(intervalStateAt(shown,300),'unknown');
  assert.deepEqual(item,original);
  assert.deepEqual(shown.active_intervals,[]);
});

test('Omen detail links the exact path and suppresses stale times',()=>{
  const ev={asset_id:'v',video_ms:1000};
  const spatial={id:'path',kind:'path',alignment_version:'clock',evidence:[ev]};
  const item={ability_id:'dark-cover',alignment_version:'clock',attribution:{evidence:[ev],features:{omen_flight:{
    path_id:'path',arrival_video_window_ms:[1000,1020],appearance_video_window_ms:{earliest_ms:null,latest_ms:1100}}}}};
  const data={source:{asset_id:'v'},ability_observations:[{cast_id:'unrelated',visual_spatial:[{...spatial,id:'other'}]},
    {cast_id:'matching',visual_spatial:[spatial]}]};
  const found=omenFlightDetails(item,data);
  assert.equal(found.spatial,spatial);
  assert.deepEqual(found.arrival,{earliest_ms:1000,latest_ms:1020});
  assert.deepEqual(found.appearance,{earliest_ms:null,latest_ms:1100});
  assert.equal(omenFlightDetails({...item,alignment_version:'changed'},data).arrival,null);
  assert.equal(omenFlightDetails(item,{...data,source:{asset_id:'other'}}).spatial,undefined);
  assert.equal(omenFlightDetails({...item,ability_id:'poison-cloud'},data),null);
  assert.equal('active_intervals' in found,false);
});
test('Omen arrival prediction uses exact path, owner and cast and suppresses stale paths',()=>{
  const ev={asset_id:'v',video_ms:1000};
  const spatial={id:'omen-flight-path',kind:'path',alignment_version:'clock',evidence:[ev]};
  const item={ability_id:'dark-cover',player_id:'1',cast_id:'c1',alignment_version:'clock',
    attribution:{evidence:[ev],features:{omen_flight:{path_id:spatial.id}}}};
  const estimate={path_id:spatial.id,player_id:'1',cast_id:'c1',status:'inferred',predicted_action_ms:2000};
  const data={source:{asset_id:'v'},ability_observations:[{visual_spatial:[spatial]}],
    omen_arrivals:{records:[estimate,{...estimate,cast_id:'c2'},{...estimate,player_id:'2'},
      {...estimate,path_id:'other'}]}};
  assert.deepEqual(omenFlightDetails(item,data).predictions,[estimate]);
  assert.equal(omenFlightDetails({...item,cast_id:null},data).predictions.length,2);
  assert.deepEqual(omenFlightDetails({...item,alignment_version:'new'},data).predictions,[]);
});
test('ownership groups exclude cast-only cues and do not imply activation',()=>{
  const frame={action_ms:0,valid_until_ms:1000,quality};
  const item={id:'piece1',player_id:'1',geometry_frames:[frame],active_intervals:[],quality,
    attribution:{status:'inferred',group_id:'cast1',candidates:[],evidence:[],features:{}}};
  assert.deepEqual(attributionCounts([item,{...item,id:'piece2'},{...item,id:'cast1',geometry_frames:[]}]),{unknown:0,ambiguous:0,inferred:1,reviewed:0});
  assert.equal(geometryAt(item,500),undefined);assert.equal(observedGeometryAt(item,500),frame);
  assert.equal(observedGeometryAt(item,1000),undefined);
});
test('manual unknown ownership clears identity without changing effect intervals',()=>{
  const item={id:'s1',player_id:'1',ability_id:'dark-cover',cast_id:'c1',geometry_frames:[{}],evidence:[{asset_id:'v'}],active_intervals:[]};
  const cleared=manualOwnership(item,{player_id:null});
  assert.equal(cleared.attribution.status,'unknown');assert.equal(cleared.cast_id,null);assert.equal(cleared.ability_id,null);
  const reviewed=manualOwnership(item,{player_id:'2',cast_id:null});
  assert.equal(reviewed.attribution.status,'reviewed');assert.equal(reviewed.attribution.method,'manual');
  assert.equal('active_intervals' in reviewed,false);
});
test('RIB cast, first observation and repeated activation keep their own times',()=>{
  const cast={id:'cast1',action_ms:-2000};
  const wall={cast_id:cast.id,observed_intervals:[{start_ms:0,end_ms:5000}],active_intervals:[{start_ms:8000,end_ms:9000},{start_ms:1000,end_ms:2000}]};
  const timing=utilityTiming(wall,[cast]);
  assert.equal(timing.cast.action_ms,-2000);
  assert.equal(timing.firstVisibleMs,0);
  assert.deepEqual(timing.activations.map(r=>r.sinceCastMs),[3000,10000]);
  assert.equal(wall.active_intervals[0].start_ms,8000);
  assert.equal(utilityTiming({...wall,cast_id:null},[cast]).activations[0].sinceCastMs,null);
  assert.equal(utilityTiming({...wall,observed_intervals:[],active_intervals:[]},[cast]).firstVisibleMs,null);
  assert.equal(utilityTiming({...wall,active_intervals:[{start_ms:-2500,end_ms:0}]},[cast]).activations[0].sinceCastMs,-500);
});
test('ultimate unknown and reset do not forward fill through missing video',()=>{
  const rows=[{player_id:'1',start_ms:-1000,end_ms:0,points:7},{player_id:'1',start_ms:1000,end_ms:2000,points:null},{player_id:'1',start_ms:2000,end_ms:3000,points:0}];
  assert.equal(ultAt(rows,'1',-1).points,7);assert.equal(ultAt(rows,'1',0),undefined);
  assert.equal(ultAt(rows,'1',1500).points,null);assert.equal(ultAt(rows,'1',2000).points,0);
});
test('wall toggles and geometry occlusion are independent',()=>{
  const frames=[{action_ms:0,valid_until_ms:500,geometry:{points:[[10,20],[30,40]]},quality},{action_ms:2000,valid_until_ms:3000,geometry:{points:[[11,21],[31,41]]},quality}];
  const wall={quality,active_intervals:[{start_ms:0,end_ms:1000},{start_ms:2000,end_ms:4000}],geometry_frames:frames};
  assert.equal(geometryAt(wall,100),frames[0]);assert.equal(geometryAt(wall,750),undefined);
  assert.equal(geometryAt(wall,1500),undefined);assert.equal(geometryAt(wall,2500),frames[1]);
  assert.equal(geometryAt({...wall,active_intervals:[],observed_intervals:[{start_ms:0,end_ms:4000}]},100),undefined);
  assert.equal(geometryAt({...wall,quality:{status:'unknown'}},100),undefined);
});
test('player positions expire and visual geometry stays in plot coordinates',()=>{
  const p={action_ms:0,valid_until_ms:1000,x:100,y:200};
  assert.deepEqual(visiblePositions({positions:[p]},999),[p]);assert.deepEqual(visiblePositions({positions:[p]},1000),[]);
  assert.deepEqual(translateShape({kind:'polyline',points:[[10,20],[30,40]],center:null,radius:null},2,3).points,[[12,23],[32,43]]);
  assert.deepEqual(translateShape({kind:'circle',center:[50,50],radius:10,points:[]},100,-100).center,[90,10]);
});

test('group tracks select the visible fragment and preserve occlusion gaps',()=>{
  const a={id:'a',attribution:{group_id:'g'},geometry_frames:[{action_ms:0,valid_until_ms:100,quality}],observed_intervals:[{start_ms:0,end_ms:100}]};
  const b={...a,id:'b',geometry_frames:[{action_ms:200,valid_until_ms:300,quality}],observed_intervals:[{start_ms:200,end_ms:300}]};
  const [group]=groupUtilityTracks([a,b],250);
  assert.equal(group.item.id,'b');assert.equal(group.members.length,2);
  assert.deepEqual(group.observedIntervals,[{start_ms:0,end_ms:100},{start_ms:200,end_ms:300}]);
  assert.equal(observedGeometryAt(a,150),undefined);assert.equal(observedGeometryAt(b,150),undefined);
});

test('possible activation never becomes definite or fills an unknown gap',()=>{
  const item={active_intervals:[{start_ms:100,end_ms:200}],possible_active_intervals:[{start_ms:0,end_ms:250},{start_ms:400,end_ms:500}]};
  assert.equal(intervalStateAt(item,50),'possible');assert.equal(intervalStateAt(item,150),'definite');
  assert.equal(intervalStateAt(item,250),'unknown');assert.equal(intervalStateAt(item,300),'unknown');
  assert.equal(intervalStateAt(item,400),'possible');assert.equal(intervalStateAt(item,500),'unknown');
});

test('component interval grouping unions overlap without inventing continuity',()=>{
  const a={id:'a',attribution:{group_id:'g'},geometry_frames:[],active_intervals:[{start_ms:0,end_ms:100}],possible_active_intervals:[{start_ms:-100,end_ms:150}]};
  const b={...a,id:'b',active_intervals:[{start_ms:50,end_ms:120},{start_ms:300,end_ms:400}],possible_active_intervals:[{start_ms:250,end_ms:450}]};
  const [group]=groupUtilityTracks([a,b],80);
  assert.deepEqual(group.activeIntervals,[{start_ms:0,end_ms:120},{start_ms:300,end_ms:400}]);
  assert.deepEqual(group.possibleIntervals,[{start_ms:-100,end_ms:150},{start_ms:250,end_ms:450}]);
  assert.equal(a.active_intervals[0].end_ms,100);
});

test('censored boundaries and reviewed results do not claim research precision',()=>{
  assert.equal(boundaryText({earliest_ms:null,latest_ms:null}),'边界未知');
  assert.equal(boundaryText({earliest_ms:null,latest_ms:1000}),'不晚于 1.000 s');
  assert.equal(boundaryText({earliest_ms:-200,latest_ms:null}),'不早于 -0.200 s');
  assert.equal(qualityTier({status:'candidate',method:'manual'}),'已复核 · 精度待验收');
  assert.equal(qualityTier({status:'confirmed',method:'manual'}),'研究精度达标');
  assert.equal(qualityTier(null),'未知');
});

test('queue links preserve source round, negative action time and stable instance id',()=>{
  const url=new URL(reviewHref({map_id:'270-m1',round_num:15,action_ms:-620,utility_id:'stable-old'}),'http://localhost');
  assert.equal(url.searchParams.get('round'),'15');assert.equal(url.searchParams.get('event_t'),'-0.62');
  assert.equal(url.searchParams.get('utility'),'stable-old');assert.equal(url.searchParams.get('enrichment_review'),'1');
});
