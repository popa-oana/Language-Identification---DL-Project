import assert from 'node:assert/strict';
import {test} from 'node:test';
import {createHash} from 'node:crypto';
import {readFileSync} from 'node:fs';
import {join} from 'node:path';
import {createMappings,encodeTexts,prepareText} from '../browser_e06/preprocessing.mjs';
import {EXAMPLES,THEME_KEY,readTheme,storeTheme,languageName,modelsFor,measureText,topFive,
  scaleFor,chartScale,barGeometry,agreementFor,createRunner} from '../browser_e06/presentation.mjs';

const root=process.argv[2]; if(!root) throw Error('Provide verified presentation bundle.');
const read=n=>JSON.parse(readFileSync(join(root,n),'utf8'));
const mappings=createMappings(read('assets/vocabulary.json'),read('assets/label_encoder.json'));
const makeLogits=(winner=0)=>Array.from({length:235},(_,i)=>i===winner?12:-i-1);
const state={config:read('config.json'),mappings};
const deferred=()=>{let resolve;const promise=new Promise(ok=>resolve=ok);return {promise,resolve};};

test('theme preference defaults to dark and persists light/dark',()=>{
  const values=new Map(),storage={getItem:k=>values.get(k),setItem:(k,v)=>values.set(k,v)};
  assert.equal(readTheme(storage),'dark');storeTheme(storage,'light');assert.equal(values.get(THEME_KEY),'light');
  assert.equal(readTheme(storage),'light');storeTheme(storage,'dark');assert.equal(readTheme(storage),'dark');
  values.set(THEME_KEY,'other');assert.equal(readTheme(storage),'dark');
  assert.equal(readTheme({getItem(){throw Error('disabled');}}),'dark');
  assert.doesNotThrow(()=>storeTheme({setItem(){throw Error('disabled');}},'light'));
});
test('language metadata includes all encoder classes, including nan',()=>{
  const source=readFileSync(join(root,'demo.mjs'),'utf8');
  const generated=source.match(/startDemo\(Object.freeze\((\{.*\})\)\);\s*$/u);
  assert.ok(generated);const names=JSON.parse(generated[1]);
  assert.deepEqual(Object.keys(names).sort(),[...mappings.labels].sort());
  assert.equal(languageName('ron',names),'Romanian');assert.equal(languageName('nan',names),'Min Nan Chinese');
  assert.equal(languageName('missing',names),'missing');assert.equal(languageName('toString',names),'toString');
});
test('valid modes and invalid modes',()=>{
  assert.deepEqual(modelsFor('B'),['B']);assert.deepEqual(modelsFor('FP32'),['FP32']);
  assert.deepEqual(modelsFor('compare'),['B','FP32']);assert.throws(()=>modelsFor('constructor'));
});
test('exactly nine authored examples in approved display order and encoder codes',()=>{
  const expected=[
    ['ron','Romanian'],['eng','English'],['fra','French'],['deu','German'],
    ['ell','Greek'],['spa','Spanish'],['ita','Italian'],['zho','Chinese'],['jpn','Japanese']
  ];
  const html=readFileSync(join(root,'index.html'),'utf8');
  const buttons=[...html.matchAll(/<button[^>]*data-example="([^"]+)"[^>]*>([^<]+)<\/button>/g)]
    .map(match=>[match[1],match[2]]);
  assert.deepEqual(buttons,expected);
  assert.deepEqual(Object.keys(EXAMPLES).sort(),expected.map(([code])=>code).sort());
  assert.ok(expected.every(([code])=>mappings.labels.includes(code)));
  assert.ok(Object.values(EXAMPLES).every(text=>measureText(text).valid));
  assert.equal(new Set(Object.values(EXAMPLES)).size,9);
  assert.match(EXAMPLES.zho,/\p{Script=Han}/u);
  assert.match(EXAMPLES.jpn,/\p{Script=Hiragana}/u);
  assert.match(EXAMPLES.ell,/\p{Script=Greek}/u);
  assert.match(EXAMPLES.ron,/[ăâîșț]/u);
});
test('long examples match the approved UTF-8 bytes and fit the frozen code-point budget',()=>{
  // Digests are of the exact user-approved authored strings, not dataset rows.
  const expected={
    ron: [196,'513dfe09cba3e49d11aecc9ca03779dcb90cd5d9aaa3a682c7c3e5bbe66b6cff'],
    zho: [95,'6e4a1501b939c32010ad4467af96528be186dee3fb6406a4f6903603c0f02602'],
    eng: [219,'4ab3739c8dac3bc3b05cec5edb610f79b1dff016420c79e77d5411376c4728aa'],
    fra: [260,'24f6a7917abbb3270adf770b1aa38fc1d3439a5122a4e3eb96e9e0ef02540161'],
    deu: [252,'e00c80c7c45d0675da1a685f1f76e7aaf736d43ee96ef16f7f4ef755822dcafd'],
    ell: [227,'c7575b1a563336401ed63b00b5ec24306c5eaa0805adef7540f04c33f6ff1762'],
    ita: [221,'62361bd472de4c1f94cae2cb0365eb0da40f6a9a7c1ec0c4af3f888e1cde23d4'],
    jpn: [95,'8547439bdd24073913fa8d8afac0284c32e77e21b533d0f720a5df3d03f92897'],
    spa: [246,'0b12b290cf6d8a916190efd4688b72a7930d4cb9a25ef62805792af1c1f1358c']
  };
  for(const [code,[length,digest]] of Object.entries(expected)){
    const text=EXAMPLES[code],prepared=prepareText(text);
    assert.equal(createHash('sha256').update(text,'utf8').digest('hex'),digest,code);
    assert.equal(prepared.normalized,text,code);
    assert.equal(prepared.prefix,text,code);
    assert.equal(prepared.normalizedLength,length,code);
    assert.deepEqual(measureText(text),{length,truncated:false,valid:true},code);
    const encoded=encodeTexts([text],mappings);
    assert.equal(encoded.ids.length,1,code);
    assert.equal(encoded.ids[0].length,length,code);
    assert.ok(encoded.mask[0].every(Boolean),code);
  }
  // The actual browser bundle begins with the exact current presentation code.
  const bundle=readFileSync(join(root,'demo.mjs'),'utf8');
  const source=readFileSync(new URL('../browser_e06/presentation.mjs',import.meta.url),'utf8');
  assert.ok(bundle.startsWith(source));
});
test('explicit theme controls and matching action-button class',()=>{
  const html=readFileSync(join(root,'index.html'),'utf8');
  assert.deepEqual([...html.matchAll(/data-theme-choice="([^"]+)"/g)].map(m=>m[1]),['light','dark']);
  assert.match(html,/<button id="clear" class="action-button"/);
  assert.match(html,/<button id="predict" class="action-button"/);
});
test('Unicode examples, NFC, whitespace and code-point truncation',()=>{
  for(const sample of Object.values(EXAMPLES)) assert.ok(measureText(sample).valid);
  assert.equal(measureText('  a\u0301\t😀 ').length,3);
  assert.deepEqual(measureText('😀'.repeat(513)),{length:513,truncated:true,valid:true});
  assert.equal(measureText(' \t\n ').valid,false);
  assert.equal(measureText('\ud800').valid,false);
});
test('signed logit geometry and common scale',()=>{
  const scale=scaleFor([{logit:-10},{logit:4},{logit:0}]);assert.equal(scale,10);
  assert.deepEqual(barGeometry(-10,scale),{left:0,width:50});
  assert.deepEqual(barGeometry(4,scale),{left:50,width:20});
  assert.deepEqual(barGeometry(0,scale),{left:50,width:0});
  assert.equal(scaleFor([{logit:0}]),1);assert.throws(()=>barGeometry(10,4));
});
test('chart domain uses full width for nonnegative logits and signed scale when needed',()=>{
  assert.deepEqual(chartScale([{logit:21.159},{logit:10}]),{scale:22,signed:false});
  assert.deepEqual(barGeometry(11,22,false),{left:0,width:50});
  assert.deepEqual(barGeometry(0,22,false),{left:0,width:0});
  assert.deepEqual(chartScale([{logit:0}]),{scale:1,signed:false});
  assert.deepEqual(chartScale([{logit:21.159},{logit:-4}]),{scale:22,signed:true});
  assert.deepEqual(chartScale([{logit:-7},{logit:-2}]),{scale:7,signed:true});
  assert.throws(()=>barGeometry(-1,22,false));
});
test('Top-5 preserves actual signed logits and stable ties',()=>{
  const logits=Array(235).fill(-10);logits[2]=-1;logits[3]=-1;
  const rows=topFive(logits,mappings);
  assert.deepEqual(rows.map(x=>x.logit),[-1,-1,-10,-10,-10]);
  assert.deepEqual(rows.slice(0,2).map(x=>x.code),[mappings.labelOf(2),mappings.labelOf(3)]);
});
test('comparison agreement only when both results are available',()=>{
  const a={rows:[{code:'ron'}]},b={rows:[{code:'eng'}]};
  assert.equal(agreementFor({B:a}),null);assert.equal(agreementFor({B:a,FP32:a}),true);
  assert.equal(agreementFor({B:a,FP32:b}),false);
});
test('comparison shares exactly the same preprocessed BS1 arrays',async()=>{
  const calls=[],events=[];
  const runner=createRunner({getState:async()=>state,getModel:async model=>({session:model}),
    predict:async(session,ids,mask)=>{calls.push({session,ids,mask});return [makeLogits()];}});
  const sample='  a\u0301 '+ '😀'.repeat(520);
  await runner.run(sample,'compare',e=>events.push(e));
  assert.deepEqual(calls.map(x=>x.session),['B','FP32']);
  assert.equal(calls[0].ids,calls[1].ids);assert.equal(calls[0].mask,calls[1].mask);
  assert.deepEqual(calls[0].ids,encodeTexts([sample],mappings).ids);
  assert.equal(calls[0].ids.length,1);assert.equal(calls[0].ids[0].length,512);
  assert.equal(events.filter(x=>x.type==='result').length,2);
});
test('failure of one model does not prevent the other running',async()=>{
  const events=[];
  const runner=createRunner({getState:async()=>state,getModel:async model=>{if(model==='B')throw Error('unavailable');return {session:model};},
    predict:async()=>[makeLogits()]});
  await runner.run('Hello','compare',e=>events.push(e));
  assert.equal(events.find(x=>x.type==='model-error').model,'B');
  assert.equal(events.find(x=>x.type==='result').model,'FP32');
});
test('invalidated async inference cannot publish old results; new request waits',async()=>{
  const gate=deferred(),started=deferred(),events=[],newEvents=[],calls=[];
  let active=0,peak=0;
  const runner=createRunner({getState:async()=>state,getModel:async model=>({session:model}),
    predict:async session=>{calls.push(session);active++;peak=Math.max(peak,active);
      if(session==='B'){started.resolve();await gate.promise;}active--;return [makeLogits()];}});
  const first=runner.run('Previous','compare',e=>events.push(e));
  await started.promise;runner.invalidate();
  const next=runner.run('Current','FP32',e=>newEvents.push(e));
  gate.resolve();await Promise.all([first,next]);
  assert.deepEqual(calls,['B','FP32']);assert.equal(peak,1);
  assert.ok(!events.some(e=>['result','complete','model-error'].includes(e.type)));
  assert.equal(newEvents.find(e=>e.type==='result').model,'FP32');
});
test('invalidated asynchronous load error is ignored',async()=>{
  const gate=deferred(),started=deferred(),events=[];
  const runner=createRunner({getState:async()=>state,getModel:async()=>{started.resolve();await gate.promise;throw Error('late error');},
    predict:async()=>[makeLogits()]});
  const first=runner.run('Previous','B',e=>events.push(e));await started.promise;runner.invalidate();
  gate.resolve();await first;assert.ok(!events.some(e=>e.type==='model-error'||e.type==='complete'));
});
test('invalid input does not run inference',async()=>{
  const events=[];let calls=0;
  const runner=createRunner({getState:async()=>state,getModel:async()=>{calls++;},predict:async()=>{calls++;}});
  await runner.run('  ','compare',e=>events.push(e));
  assert.equal(calls,0);assert.ok(events.some(e=>e.type==='input-error'));
});
