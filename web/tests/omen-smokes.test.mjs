import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import ts from 'typescript';
const source=await readFile(new URL('../src/lib/enrichment.ts',import.meta.url),'utf8');
const {outputText}=ts.transpileModule(source,{compilerOptions:{module:ts.ModuleKind.ES2022,target:ts.ScriptTarget.ES2022}});
const {omenSmokesAt,omenSmokeExport}=await import(`data:text/javascript;base64,${Buffer.from(outputText).toString('base64')}`);
const packet=()=>({map_id:'270-m1',round_num:1,generation:'g',revision:2,action_end_ms:10000,omen_smokes:{generation:'g',revision:2,rows:[
 {cast_id:'a',center_plot_percent:[20,30],confidence:'supported',estimate:{start_ms:1000,end_ms:16000}},
 {cast_id:'b',center_plot_percent:[25,30],confidence:'low',estimate:{start_ms:2000,end_ms:4000}},
 {cast_id:'c',center_plot_percent:null,confidence:'unknown',estimate:null}]}});
test('estimated centres use half-open lifecycle, independent of observed gaps',()=>{
 const d=packet();assert.equal(omenSmokesAt(d,999).length,0);assert.equal(omenSmokesAt(d,1000).length,1);
 assert.equal(omenSmokesAt(d,3000).length,2);assert.equal(omenSmokesAt(d,4000).length,1);
 assert.equal(omenSmokesAt(d,9999).length,1);assert.equal(omenSmokesAt(d,10000).length,0);
 assert.equal(d.omen_smokes.rows[0].estimate.end_ms,16000);
});
test('low confidence is filterable and stale results are hidden',()=>{
 const d=packet();assert.equal(omenSmokesAt(d,3000,false).length,1);
 d.revision++;assert.equal(omenSmokesAt(d,3000).length,0);
 d.revision--;d.generation='next';assert.equal(omenSmokesAt(d,3000).length,0);
});
test('export uses exactly current API result including natural expiry',()=>{
 const d=packet();assert.deepEqual(omenSmokeExport(d),{map_id:d.map_id,round_num:1,...d.omen_smokes});
});
