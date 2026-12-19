// Run with Node against the prepared synthetic bundle (no browser or raw dataset).
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {join} from 'node:path';
import {createMappings,encodeTexts,validateInputs,rank} from '../browser_e06/preprocessing.mjs';
import {test} from 'node:test';
const root=process.argv[2];if(!root)throw Error('Provide prepared E06 bundle path');
const read=n=>JSON.parse(readFileSync(join(root,n),'utf8'));
const map=createMappings(read('assets/vocabulary.json'),read('assets/label_encoder.json')), fixtures=read('synthetic-fixtures.json');
for(const f of fixtures.preprocessing.valid)test(f.name,()=>assert.deepEqual(encodeTexts(f.texts,map),f.expected));
for(const f of fixtures.preprocessing.invalid)test(f.name,()=>assert.throws(()=>encodeTexts(f.texts,map)));
test('all frozen token and label mappings',()=>{map.tokens.slice(2).forEach((c,i)=>assert.equal(map.idOf(c),i+2));map.labels.forEach((v,i)=>assert.equal(map.labelOf(i),v));assert.ok(map.labels.includes('nan'));});
test('PAD contract',()=>assert.deepEqual(validateInputs([[1,0,2]],[[true,false,true]]),[1,3]));
for(const [name,ids,mask] of [['all PAD',[[0]],[[false]]],['negative ID',[[-1]],[[true]]],['invalid mask',[[1]],[[false]]],['numeric mask',[[1]],[[1]]],['ragged',[[1],[1,2]],[[true],[true,true]]],['too long',[Array(513).fill(1)],[Array(513).fill(true)]]])test(name,()=>assert.throws(()=>validateInputs(ids,mask)));
test('first class wins ties',()=>assert.deepEqual(rank(Array(235).fill(0)),[0,1,2,3,4]));
