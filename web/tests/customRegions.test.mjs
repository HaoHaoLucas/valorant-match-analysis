import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import ts from 'typescript';
const source=await readFile(new URL('../src/lib/customRegions.ts',import.meta.url),'utf8');
const {outputText}=ts.transpileModule(source,{compilerOptions:{module:ts.ModuleKind.ES2022,target:ts.ScriptTarget.ES2022}});
const {rectangle,validPolygon,customRegionAt,parseRegionSet,nameError,regionStorageKey}=await import(`data:text/javascript;base64,${Buffer.from(outputText).toString('base64')}`);
const region=(id,name,a,b)=>({id:'custom-'+id,name,group:'自定义',original_name:name,polygon:rectangle(a,b)});
test('reverse dragging normalizes a rectangle in map percent space',()=>{
  const poly=rectangle([70,80],[20,30]);assert.deepEqual(poly,[[20,30],[70,30],[70,80],[20,80]]);assert.equal(validPolygon(poly),true);
  assert.equal(validPolygon(rectangle([20,20],[20.2,50])),false);
  assert.equal(validPolygon([[0,0],[101,0],[101,50],[0,50]]),false);
});
test('custom regions include boundaries but never guess overlaps or missing locations',()=>{
  const regions=[region('a','A 主道',[10,10],[50,50]),region('b','B 主道',[40,40],[80,80])];
  assert.equal(customRegionAt([10,10],regions),'custom-a');
  assert.equal(customRegionAt([45,45],regions),'unknown');
  assert.equal(customRegionAt([95,95],regions),'unknown');
  assert.equal(customRegionAt(null,regions),'unknown');assert.equal(customRegionAt([Infinity,0],regions),'unknown');
});
test('concave polygon classification excludes its bounding box cutout and accepts either winding',()=>{
  const polygon=[[10,10],[80,10],[80,30],[30,30],[30,80],[10,80]];
  for(const p of [polygon,[...polygon].reverse()]) {
    assert.equal(validPolygon(p),true);
    const regions=[{id:'custom-l',name:'L 形通道',polygon:p}];
    assert.equal(customRegionAt([20,60],regions),'custom-l');
    assert.equal(customRegionAt([60,20],regions),'custom-l');
    assert.equal(customRegionAt([60,60],regions),'unknown');
    assert.equal(customRegionAt([30,50],regions),'custom-l');
    assert.equal(customRegionAt([30,30],regions),'custom-l');
    assert.equal(parseRegionSet(JSON.stringify({version:1,mode:'custom',regions})).regions[0].polygon.length,6);
  }
  const triangle=[{id:'custom-t',polygon:[[0,0],[100,0],[0,100]]}];
  assert.equal(customRegionAt([75,75],triangle),'unknown');
  assert.equal(customRegionAt([50,50],triangle),'custom-t');
});
test('reject crossing, repeated, touching and degenerate polygon edges',()=>{
  for(const polygon of [
    [[10,10],[80,80],[10,80],[80,10]],
    [[0,0],[80,0],[20,0],[20,80],[0,80]],
    [[0,0],[80,0],[80,80],[40,0],[0,80]],
    [[0,0],[80,0],[80,0],[0,80]],
    [[0,0],[40,40],[80,80]],
    [[0,0],[80,0]],
    [[0,0],[80,0],[80,80],[0,0]],
  ]) assert.equal(validPolygon(polygon),false,JSON.stringify(polygon));
  assert.equal(validPolygon([[0,0],[40,0],[80,0],[80,80],[0,80]]),true);
});
test('region storage is map-scoped, versioned, and validates editable definitions',()=>{
  assert.notEqual(regionStorageKey('lotus'),regionStorageKey('haven'));
  const regions=[region('a','A 主道',[10,10],[30,30])];
  const saved=parseRegionSet(JSON.stringify({version:1,mode:'custom',regions}));assert.equal(saved.regions[0].name,'A 主道');assert.equal(saved.mode,'custom');
  assert.equal(parseRegionSet(null).mode,'system');
  assert.throws(()=>parseRegionSet(JSON.stringify({version:2,mode:'custom',regions})));
  assert.throws(()=>parseRegionSet(JSON.stringify({version:1,mode:'custom',regions:[...regions,...regions]})));
  assert.ok(nameError('  ',regions));assert.ok(nameError('A 主道',regions));assert.equal(nameError('A 主道',regions,'custom-a'),'');
});
