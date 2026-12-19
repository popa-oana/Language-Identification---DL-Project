import * as ort from '/runtime/ort.wasm.min.mjs';
import {createMappings, validateInputs, CLASSES} from './preprocessing.mjs';

ort.env.wasm.numThreads=1;
ort.env.wasm.proxy=false;
ort.env.wasm.simd='fixed';
ort.env.wasm.wasmPaths={mjs:new URL('/runtime/ort-wasm-simd-threaded.mjs',location.href).href,wasm:new URL('/runtime/ort-wasm-simd-threaded.wasm',location.href).href};
export function simdAvailable() {
  return WebAssembly.validate(new Uint8Array([0,97,115,109,1,0,0,0,1,4,1,96,0,0,3,2,1,0,10,30,1,28,0,65,0,253,15,253,12,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,253,186,1,26,11]));
}
export const environment=()=>({version:ort.env.versions.web,provider:'wasm',numThreads:ort.env.wasm.numThreads,simd:simdAvailable(),simdSetting:ort.env.wasm.simd,proxy:ort.env.wasm.proxy,userAgent:navigator.userAgent,hardwareConcurrency:navigator.hardwareConcurrency,crossOriginIsolated,platform:navigator.platform});
export async function fetchVerified(path,asset) {
  const t=performance.now(),res=await fetch(path,{cache:'no-store'});
  if(!res.ok)throw new Error(`Load failed: ${path} (${res.status})`);
  const buffer=await res.arrayBuffer(), fetchMs=performance.now()-t;
  const start=performance.now(),sha=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',buffer)),b=>b.toString(16).padStart(2,'0')).join('');
  if(buffer.byteLength!==asset.size_bytes||sha!==asset.sha256)throw new Error(`Integrity mismatch: ${path}`);
  return {buffer,fetchMs,verificationMs:performance.now()-start};
}
export async function loadMappings(config) {
  const files=await Promise.all(['vocabulary.json','label_encoder.json'].map(n=>fetchVerified('/assets/'+n,config.assets[n])));
  return createMappings(...files.map(x=>JSON.parse(new TextDecoder('utf-8',{fatal:true}).decode(x.buffer))));
}
export async function loadModel(model,config) {
  if(!['FP32','B'].includes(model)||ort.env.versions.web!=='1.23.2'||!simdAvailable())throw new Error('Required WASM SIMD runtime or frozen model unavailable');
  const filename=config.models[model], {buffer,fetchMs,verificationMs}=await fetchVerified('/assets/'+filename,config.assets[filename]);
  const start=performance.now();
  const session=await ort.InferenceSession.create(buffer,{executionProviders:['wasm'],graphOptimizationLevel:'all'});
  const sessionMs=performance.now()-start;
  if(JSON.stringify(session.inputNames)!==JSON.stringify(['input_ids','attention_mask'])||JSON.stringify(session.outputNames)!==JSON.stringify(['logits'])) {await session.release();throw new Error('Model contract mismatch');}
  return {session,loading:{fetchMs,verificationMs,sessionMs,bytes:buffer.byteLength}};
}
export async function infer(session,ids,mask) {
  const dims=validateInputs(ids,mask);
  const feeds={input_ids:new ort.Tensor('int64',BigInt64Array.from(ids.flat(),BigInt),dims),attention_mask:new ort.Tensor('bool',Uint8Array.from(mask.flat(),Number),dims)};
  const result=await session.run(feeds), out=result.logits;
  try {
    if(out.type!=='float32'||out.dims.length!==2||out.dims[0]!==dims[0]||out.dims[1]!==CLASSES||out.data.length!==dims[0]*CLASSES||!out.data.every(Number.isFinite))throw new Error('Malformed model output');
    return Array.from({length:dims[0]},(_,i)=>Array.from(out.data.slice(i*CLASSES,(i+1)*CLASSES)));
  } finally {out?.dispose();Object.values(feeds).forEach(t=>t.dispose());}
}
