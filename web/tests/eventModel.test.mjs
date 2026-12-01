import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import ts from 'typescript';
const source=await readFile(new URL('../src/views/eventModel.ts',import.meta.url),'utf8');
const {outputText}=ts.transpileModule(source,{compilerOptions:{module:ts.ModuleKind.ES2022,target:ts.ScriptTarget.ES2022}});
const {filterCombat,eventXY,timeBins,inBin,sourceRounds,medianTime,regionLabelAnchor}=await import(`data:text/javascript;base64,${Buffer.from(outputText).toString('base64')}`);
const events=[
  {id:'a',kind:'kill',actor_id:'1',lineup_id:'l',t:10,round_key:'r',actor_xy:[1,2],target_xy:[3,4]},
  {id:'b',kind:'kill',actor_id:'1',lineup_id:'l',t:20,round_key:'r',actor_xy:[5,6],target_xy:null},
  {id:'c',kind:'kill',actor_id:'2',lineup_id:'l',t:230,round_key:'s'},
];
test('selected killer controls both positions, null victim stays null',()=>{
  const es=filterCombat(events,['1'],'l',10,20);assert.equal(es.length,2);
  assert.deepEqual(eventXY(es[0],'actor'),[1,2]);assert.deepEqual(eventXY(es[0],'target'),[3,4]);assert.equal(eventXY(es[1],'target'),null);
  assert.equal(filterCombat(events,[],'l').length,0);
});
test('bins preserve exact boundary and long tails; event sums match',()=>{
  const bins=timeBins(events);assert.ok(bins.includes(230));assert.equal(events.filter(e=>inBin(e,10)).length,1);
  assert.equal(bins.reduce((sum,b)=>sum+events.filter(e=>inBin(e,b)).length,0),events.length);
});
test('source rounds deduplicate separately from event count and medians',()=>{
  assert.equal(sourceRounds({rounds:[{key:'r'},{key:'s'}]},events.slice(0,2)).length,1);
  assert.equal(medianTime(events.slice(0,2)),15);assert.equal(medianTime([]),null);
});
test('regionLabelAnchor stays inside convex and concave L-shaped polygons',()=>{
  assert.deepEqual(regionLabelAnchor([[10,20],[30,20],[30,40],[10,40]]),[20,30]);
  // L-shaped concave polygon whose bounding-box center (25,25) is outside
  const [ax,ay]=regionLabelAnchor([[0,0],[10,0],[10,40],[40,40],[40,50],[0,50]]);
  assert.ok((ax>0 && ax<10 && ay>0 && ay<50) || (ax>0 && ax<40 && ay>40 && ay<50),`anchor (${ax},${ay}) must lie inside L`);
});
