import {encodeTexts,rank} from './preprocessing.mjs';
import {environment,fetchVerified,loadMappings,loadModel,infer} from './runtime.mjs';

const params=new URLSearchParams(location.search);
const token=params.get('token'), model=params.get('model');
const status=document.getElementById('status'), progress=document.getElementById('progress');
const eq=(a,b)=>a.length===b.length&&a.every((x,i)=>x===b[i]);
const groups=(rows,size)=>Array.from({length:Math.ceil(rows.length/size)},(_,i)=>rows.slice(i*size,(i+1)*size));
const pad=rows=>{const width=Math.max(...rows.map(r=>r.ids.length));const ids=rows.map(r=>[...r.ids,...Array(width-r.ids.length).fill(0)]);return {ids,mask:ids.map(r=>r.map(x=>x!==0))};};
const pause=()=>new Promise(resolve=>setTimeout(resolve,0));
const request=async(path,options)=>{const res=await fetch(path,{cache:'no-store',...options});if(!res.ok)throw Error(`Evidence request failed: ${res.status} ${await res.text()}`);return res;};
const sha=async data=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',data)),x=>x.toString(16).padStart(2,'0')).join('');
const base='/private/'+token;
const visibilityChanges=[];
document.addEventListener('visibilitychange',()=>visibilityChanges.push({state:document.visibilityState,timestampMs:performance.now()}));

async function saveLogits(name,rows){
  if(rows.some(r=>r.length!==235||!r.every(Number.isFinite)))throw Error('Invalid logits');
  if(new Uint8Array(new Uint16Array([1]).buffer)[0]!==1)throw Error('Little-endian platform required');
  const data=new Float32Array(rows.length*235);rows.forEach((r,i)=>data.set(r,i*235));
  await request(base+'/evidence/'+model+'/'+name,{method:'POST',headers:{'Content-Type':'application/octet-stream'},body:data});
}
async function loadRows(entry,mappings){
  const data=(await fetchVerified(base+'/inputs/'+entry.name,entry)).buffer;
  const rows=JSON.parse(new TextDecoder('utf-8',{fatal:true}).decode(data));
  if(rows.length!==entry.count)throw Error('Input row count mismatch');
  const verified=await Promise.all(rows.map(async r=>{
    const encoded=encodeTexts([r.text],mappings);
    if(!eq(encoded.ids[0],r.ids)||!encoded.mask[0].every(Boolean)
       ||await sha(new TextEncoder().encode(encoded.prepared[0].normalized))!==r.normalized_sha256)throw Error('Preprocessing mismatch at '+r.id);
    return {...r,ids:encoded.ids[0]};
  }));
  return verified;
}
async function timing(parts,size,call){
  const raw=[];
  for(let pass=0;pass<7;pass++){
    const samples=[];
    status.textContent=`${model}: ${size===1?'singleton':'batch 32'} timing pass ${pass+1}/7`;
    for(let i=0;i<parts.length;i++){
      const t=performance.now();await call(parts[i]);samples.push(performance.now()-t);
      if(i%128===0)await pause();
    }
    if(pass>=2)raw.push(samples);
  }
  return {warmups:2,passes:5,samples_per_pass:1000,batch_size:size,raw_ms:raw};
}
async function run(){
  const env=environment(), initialVisibility=document.visibilityState;
  if(!['FP32','B'].includes(model)||!token)throw Error('Missing private run identity');
  const response=await request(base+'/config.json');
  const configBuffer=await response.arrayBuffer(),configSha=await sha(configBuffer);
  const config=JSON.parse(new TextDecoder().decode(configBuffer));
  if(config.scope!=='validation'||config.samples!==23276||config.classes!==235)throw Error('Invalid validation configuration');
  const expectedBrowser=response.headers.get('X-Expected-Browser');
  const isEdge=env.userAgent.includes('Edg/'),isChrome=env.userAgent.includes('Chrome/')&&!isEdge;
  if((expectedBrowser==='Edge'&&!isEdge)||(expectedBrowser==='Chrome'&&!isChrome))throw Error('Wrong browser identity');
  if(env.version!=='1.23.2'||env.provider!=='wasm'||env.numThreads!==1||!env.simd||!env.crossOriginIsolated)throw Error('Runtime configuration mismatch');
  const mappingStart=performance.now(),mappings=await loadMappings(config),mappingMs=performance.now()-mappingStart;
  const loaded=await loadModel(model,config),session=loaded.session;
  try{
    const bench=await loadRows(config.benchmark,mappings);
    const cohortIdsSha=await sha(new TextEncoder().encode(bench.map(r=>r.id).join('\n')+'\n'));
    if(cohortIdsSha!==config.benchmark_ids_sha256)throw Error('Benchmark identity mismatch');
    let b=pad(bench.slice(0,1));let t=performance.now();await infer(session,b.ids,b.mask);const first=performance.now()-t;
    const evaluationSeconds={},timings={};
    for(const size of [1,32]){
      const started=performance.now();
      for(const entry of config.chunks){
        const rows=await loadRows(entry,mappings),values=[];
        for(const part of groups(rows,size)){
          const batch=pad(part);values.push(...await infer(session,batch.ids,batch.mask));
        }
        await saveLogits(`bs${size}-${String(entry.start).padStart(5,'0')}.f32`,values);
        progress.value=entry.start+entry.count;
        status.textContent=`${expectedBrowser} / ${model} / batch ${size}: ${progress.value}/${config.samples}`;
        await pause();
      }
      evaluationSeconds[size]=(performance.now()-started)/1000;
    }
    for(const size of [1,32]){
      const parts=groups(bench,size).map(pad);
      timings['model_bs'+size]=await timing(parts,size,p=>infer(session,p.ids,p.mask));
    }
    timings.end_to_end_bs1=await timing(groups(bench,1),1,async part=>{
      const data=encodeTexts(part.map(r=>r.text),mappings);
      const out=await infer(session,data.ids,data.mask);
      return out.map(row=>rank(row).map(i=>mappings.labelOf(i)));
    });
    status.textContent=model+': fixed-width batch composition check';
    const mixed=[],single=[];
    for(const part of groups(bench,32)){
      const batch=pad(part);
      mixed.push(...await infer(session,batch.ids,batch.mask));
      for(let i=0;i<part.length;i++)single.push(...await infer(session,[batch.ids[i]],[batch.mask[i]]));
      await pause();
    }
    await saveLogits('composition-mixed.f32',mixed);
    await saveLogits('composition-singleton.f32',single);
    const report={scope:'validation',runtime:expectedBrowser,model,samples:config.samples,
      environment:env,loading:loaded.loading,mapping_ms:mappingMs,first_inference_ms:first,
      timings,evaluation_seconds:evaluationSeconds,benchmark_ids_sha256:cohortIdsSha,
      config_sha256:configSha,initial_visibility:initialVisibility,visibility_changes:visibilityChanges,
      preprocessing:{normalized_hashes_and_token_ids_checked:true,rows_per_condition:config.samples},errors:[]};
    const done=await request(base+'/evidence/'+model+'/report.json',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(report)});
    const next=await done.json();
    await session.release();
    if(next.nextModel){location.replace('/validation.html?token='+encodeURIComponent(token)+'&model='+next.nextModel);return;}
    status.textContent='Validation evidence exported. All requested graphs completed.';
  }catch(e){try{await session.release();}catch{}throw e;}
}
run().catch(async e=>{
  status.textContent='Validation stopped: '+String(e);
  try{await request(base+'/failure/'+model,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({error:String(e),environment:environment(),visibilityChanges})});}catch{}
});
