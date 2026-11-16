import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import ts from 'typescript';
const source=await readFile(new URL('../src/lib/enrichment.ts',import.meta.url),'utf8');
const {outputText}=ts.transpileModule(source,{compilerOptions:{module:ts.ModuleKind.ES2022,target:ts.ScriptTarget.ES2022}});
const {omenLocationsAt,omenLocationExport}=await import(`data:text/javascript;base64,${Buffer.from(outputText).toString('base64')}`);
const packet=()=>({map_id:'270-m1',round_num:2,generation:'g',revision:1,action_end_ms:5000,omen_locations:{generation:'g',revision:1,rows:[
 {id:'unknown',player_id:null,center_plot_percent:[20,30],estimate:null},
 {id:'known',player_id:'one',center_plot_percent:[40,50],estimate:{start_ms:1000,end_ms:9000}}]}});
test('overview retains unknown owner and missing timing at every replay time',()=>{
 const d=packet();for(const t of [-100,0,1000,9000])assert.equal(omenLocationsAt(d,'overview',t).length,2);
 assert.equal(omenLocationsAt(d,'overview',0,'unknown')[0].id,'unknown');
 assert.equal(omenLocationsAt(d,'overview',0,'resolved')[0].id,'known');
});
test('timed view uses estimates only, with half-open round clipping',()=>{
 const d=packet();assert.equal(omenLocationsAt(d,'timed',999).length,0);
 assert.equal(omenLocationsAt(d,'timed',1000).length,1);assert.equal(omenLocationsAt(d,'timed',5000).length,0);
});
test('stale revisions are hidden and export matches current result',()=>{
 const d=packet();assert.deepEqual(omenLocationExport(d),{map_id:d.map_id,round_num:2,...d.omen_locations});
 d.revision++;assert.equal(omenLocationsAt(d,'overview',0).length,0);
});
