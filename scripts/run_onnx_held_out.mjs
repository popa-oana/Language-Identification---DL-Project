// Run frozen graphs only, using the audited local WASM runtime and BS1.
import {readFileSync, writeFileSync, openSync, writeSync, closeSync} from 'node:fs';
import {join, resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {createHash} from 'node:crypto';
import {performance} from 'node:perf_hooks';
const [bundleArg, mode, outputArg, inputArg] = process.argv.slice(2);
if (!bundleArg || !outputArg || !['--preflight', '--execute-held-out'].includes(mode))
  throw Error('Usage: node script bundle --preflight|--execute-held-out output [encoded-input]');
const bundle=resolve(bundleArg), output=resolve(outputArg);
const manifest=JSON.parse(readFileSync(join(bundle,'config.json'),'utf8'));
const sha=b=>createHash('sha256').update(b).digest('hex');
function verified(name, ref) {
  const b=readFileSync(join(bundle,name));
  if(b.length!==ref.size_bytes || sha(b)!==ref.sha256) throw Error('Fingerprint mismatch: '+name);
  return b;
}
if(manifest.freeze_sha256!=='b02ed575555b7e8eee5107cd572600a64f9dda627bb409ef71b22e5110a7528e') throw Error('Freeze mismatch');
for(const [n,r] of Object.entries(manifest.runtime_assets)) verified('runtime/'+n,r);
for(const [n,r] of Object.entries(manifest.assets)) verified('assets/'+n,r);
const ort=await import(pathToFileURL(join(bundle,'runtime','ort.wasm.min.mjs')).href);
ort.env.wasm.numThreads=1;
ort.env.wasm.proxy=false;
ort.env.wasm.simd='fixed';
ort.env.wasm.wasmPaths={mjs:pathToFileURL(join(bundle,'runtime','ort-wasm-simd-threaded.mjs')).href,
  wasm:pathToFileURL(join(bundle,'runtime','ort-wasm-simd-threaded.wasm')).href};
ort.env.wasm.wasmBinary=verified('runtime/ort-wasm-simd-threaded.wasm',manifest.runtime_assets['ort-wasm-simd-threaded.wasm']);
if(ort.env.versions.web!=='1.23.2') throw Error('Wrong runtime version');
const sessions={};
for(const name of ['FP32','B']){
  const n=manifest.models[name], b=verified('assets/'+n,manifest.assets[n]);
  sessions[name]=await ort.InferenceSession.create(new Uint8Array(b),{executionProviders:['wasm'],graphOptimizationLevel:'all'});
  if(JSON.stringify(sessions[name].inputNames)!=='["input_ids","attention_mask"]' ||
     JSON.stringify(sessions[name].outputNames)!=='["logits"]') throw Error('Input/output contract mismatch');
}
function rank(data) {
  // Stable Top-5 without sorting all 235 classes; ties retain lower ID.
  const best=[];
  for(let i=0;i<data.length;i++){
    let j=0;
    while(j<best.length && data[best[j]]>=data[i]) j++;
    if(j<5){best.splice(j,0,i);if(best.length>5)best.pop();}
  }
  return best;
}
async function infer(session,ids,mask) {
  if(ids.length<1||ids.length>512||ids.length!==mask.length) throw Error('Invalid BS1 width');
  const feeds={input_ids:new ort.Tensor('int64',BigInt64Array.from(ids,BigInt),[1,ids.length]),
    attention_mask:new ort.Tensor('bool',Uint8Array.from(mask,Number),[1,ids.length])};
  let t;
  try {
    t=(await session.run(feeds)).logits;
    if(t.type!=='float32' || t.dims[0]!==1 || t.dims[1]!==235 ||
       t.data.length!==235 || !t.data.every(Number.isFinite)) throw Error('Invalid logits');
    return Float32Array.from(t.data);
  } finally {t?.dispose();Object.values(feeds).forEach(x=>x.dispose());}
}
function setEqual(a,b){return a.length===b.length && a.every(x=>b.includes(x));}
const runtime={node:process.version,ort:ort.env.versions.web,provider:'wasm',threads:1,proxy:false,simd:'fixed',
  graph_optimization:'all',batch_size:1,platform:process.platform,arch:process.arch};
if(mode==='--preflight'){
  const fixtures=JSON.parse(verified('synthetic-fixtures.json',manifest.synthetic_fixtures));
  const chrome=JSON.parse(readFileSync(join(bundle,'chrome_reference.json'),'utf8'));
  const checks=[];
  for(const c of fixtures.cases.filter(c=>c.ids.length===1)){
    for(const name of ['FP32','B']){
      const logits=await infer(sessions[name],c.ids[0],c.mask[0]), refer=chrome.models[name].cases[c.id].logits[0];
      const cpu=c.cpu[name][0], top=rank(logits);
      const maximum=(a)=>Math.max(...Array.from(logits,(v,i)=>Math.abs(v-a[i])));
      const item={case:c.id,model:name,top1_chrome:top[0]===rank(refer)[0],top5_chrome:setEqual(top,rank(refer)),
        max_abs_chrome:maximum(refer),top1_archived_cpu:top[0]===rank(cpu)[0],max_abs_archived_cpu:maximum(cpu)};
      checks.push(item);
    }
  }
  const passed=checks.length===10 && checks.every(x=>x.top1_chrome);
  writeFileSync(output,JSON.stringify({runtime,passed,checks},null,2)+'\n',{flag:'wx'});
  if(!passed)throw Error('Known-sample preflight did not pass');
  console.log('Known-sample checks:',checks.length,'PASS');
} else {
  if(!inputArg) throw Error('Private verified encoded input required');
  const input=readFileSync(resolve(inputArg)), inputHash=sha(input);
  const preflight=JSON.parse(readFileSync(join(bundle,'preflight.json'),'utf8'));
  if(!preflight.passed || JSON.stringify(preflight.runtime)!==JSON.stringify(runtime)) throw Error('Preflight not passed');
  const count=input.readUInt32LE(0); if(count!==117500)throw Error('Unexpected official count');
  const results=Buffer.alloc(count*20); let off=4;
  const start=performance.now();
  for(let i=0;i<count;i++){
    const width=input.readUInt16LE(off);off+=2;
    if(width<1||width>512||off+width*2>input.length)throw Error('Bad input width');
    const ids=new Uint16Array(width), mask=new Uint8Array(width).fill(1);
    for(let j=0;j<width;j++){const v=input.readUInt16LE(off);off+=2;if(v===0||v>=10363)throw Error('Bad token');ids[j]=v;}
    for(const [m,name] of ['FP32','B'].entries()){
      const top=rank(await infer(sessions[name],ids,mask));
      for(let j=0;j<5;j++)results.writeUInt16LE(top[j],i*20+m*10+j*2);
    }
    if((i+1)%5000===0) console.log('Official paired rows:',i+1,'/',count,'elapsed s',((performance.now()-start)/1000).toFixed(1));
  }
  if(off!==input.length)throw Error('Unexpected trailing encoded input bytes');
  writeFileSync(output,results,{flag:'wx'});
  writeFileSync(output+'.json',JSON.stringify({runtime,samples:count,input_sha256:inputHash,
    output_sha256:sha(results),wall_seconds:(performance.now()-start)/1000},null,2)+'\n',{flag:'wx'});
  console.log('Completed',count,'paired rows');
}
for(const session of Object.values(sessions))await session.release();
