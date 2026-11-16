import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import ts from 'typescript';
const source=await readFile(new URL('../src/lib/enrichment.ts',import.meta.url),'utf8');
const {outputText}=ts.transpileModule(source,{compilerOptions:{module:ts.ModuleKind.ES2022,target:ts.ScriptTarget.ES2022}});
const {lastPositionRevision}=await import(`data:text/javascript;base64,${Buffer.from(outputText).toString('base64')}`);
const edit=(revision,record_id='p',collection='smoke_positions')=>({revision,record_id,collection,operation:'upsert'});
test('generic smoke undo survives remount and remains separate from old Omen edits',()=>{
 const data={history:[edit(1),edit(2,'p','smoke_position_candidates'),edit(3,'other')]};
 assert.equal(lastPositionRevision(data,'smoke_positions','p'),1);
 assert.equal(lastPositionRevision(data,'smoke_position_candidates','p'),2);
});
test('reverts and reverted reverts select the latest active position edit',()=>{
 const data={history:[edit(1),edit(2),{revision:3,operation:'revert',revert_revision:2}]};
 assert.equal(lastPositionRevision(data,'smoke_positions','p'),1);
 data.history.push({revision:4,operation:'revert',revert_revision:3});
 assert.equal(lastPositionRevision(data,'smoke_positions','p'),2);
});
