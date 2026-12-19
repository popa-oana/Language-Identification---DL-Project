import {encodeTexts,rank,validateInputs} from './preprocessing.mjs';
import {environment, fetchVerified, loadMappings, loadModel, infer} from './runtime.mjs';

const equal=(a,b)=>JSON.stringify(a)===JSON.stringify(b), status=document.getElementById('status');
const ATOL=2e-5,RTOL=1e-4;
function diff(ref,cand){
  if(ref.length!==cand.length||!ref.length)throw Error('Mismatched output batch');
  let max=0,sum=0,squares=0,count=0,allclose=true,top1=0,top5=0;
  for(let i=0;i<ref.length;i++){
    if(ref[i].length!==235||cand[i].length!==235)throw Error('Wrong class count');
    for(let j=0;j<235;j++){const a=ref[i][j],b=cand[i][j],d=Math.abs(a-b);if(!Number.isFinite(d))throw Error('Nonfinite output');max=Math.max(max,d);sum+=d;squares+=d*d;count++;allclose &&= d<=ATOL+RTOL*Math.abs(a);}
    const a=rank(ref[i]),b=rank(cand[i]);top1+=Number(a[0]===b[0]);top5+=Number(equal([...a].sort((x,y)=>x-y),[...b].sort((x,y)=>x-y)));
  }
  return {samples:ref.length,max_abs:max,mean_abs:sum/count,rmse:Math.sqrt(squares/count),allclose,top1_agreement_count:top1,top5_set_agreement_count:top5};
}
function test(name,fn){try{return {name,passed:Boolean(fn())};}catch(e){return {name,passed:false,error:String(e)};}}
function rejects(fn){try{fn();return false;}catch{return true;}}
function contracts(m){return [
  test('valid PAD mask',()=>equal(validateInputs([[1,0],[10362,2]],[[true,false],[true,true]]),[2,2])),
  test('noncontiguous mask',()=>equal(validateInputs([[1,0,2]],[[true,false,true]]),[1,3])),
  ...[['ragged',[[1],[1,2]],[[true],[true,true]]],['negative',[[-1]],[[true]]],['out of range',[[10363]],[[true]]],['fraction',[[1.5]],[[true]]],['numeric mask',[[1]],[[1]]],['mask mismatch',[[0,1]],[[true,true]]],['all PAD',[[0]],[[false]]],['too long',[Array(513).fill(1)],[Array(513).fill(true)]],['empty',[],[]],['rank one',[1],[true]]].map(([n,i,a])=>test(n,()=>rejects(()=>validateInputs(i,a)))),
  test('mapping round trips',()=>m.tokens.slice(2).every((c,i)=>m.idOf(c)===i+2)&&m.labels.every((c,i)=>m.labelOf(i)===c)&&m.labels.includes('nan')),
  test('unknown supplementary',()=>m.idOf('\u{10ffff}')===1),test('tie ordering',()=>equal(rank(Array(235).fill(0)),[0,1,2,3,4]))
];}
async function timing(session,c){const times=[];for(let i=0;i<7;i++){const t=performance.now();await infer(session,c.ids,c.mask);if(i>=2)times.push(performance.now()-t);}const sorted=[...times].sort((a,b)=>a-b);return {case:c.id,shape:[c.ids.length,c.ids[0].length],warmups:2,passes:5,raw_ms:times,median_ms:sorted[2],p95_ms:sorted[Math.ceil(.95*sorted.length)-1],throughput_examples_s:1000*c.ids.length*times.length/times.reduce((a,b)=>a+b,0),boundary:'validated preencoded arrays through checked inference, including tensor construction and output copy'};}
async function demoSmoke(){
  const iframe=document.createElement('iframe');iframe.hidden=true;iframe.src='/';document.body.append(iframe);
  const pause=ms=>new Promise(r=>setTimeout(r,ms));
  try{
    for(let i=0;i<200&&!iframe.contentDocument?.getElementById('predict');i++)await pause(50);
    const doc=iframe.contentDocument,button=doc.getElementById('predict');if(!button)throw Error('Demo did not load');
    // Wait until module and listener are installed (the first click must disable the button).
    await pause(500);doc.getElementById('text').value='Cafe\u0301 — synthetic demonstration. 🚀';button.click();
    for(let i=0;i<400&&button.disabled;i++)await pause(50);
    const ok=!doc.getElementById('result').hidden&&doc.getElementById('rank').children.length===5&&doc.getElementById('status').textContent.startsWith('Completed locally');
    return {passed:ok,status:doc.getElementById('status').textContent,model:doc.getElementById('model').value,languageCode:doc.getElementById('label').textContent};
  }finally{iframe.remove();}
}
async function run(){
  const report={environment:environment(),preprocessing:[],contract:[],models:{},browser_B_vs_browser_FP32:{},errors:[]};
  try{
    const config=await (await fetch('/config.json')).json();
    const mappings=await loadMappings(config),fixtures=JSON.parse(new TextDecoder().decode((await fetchVerified('/synthetic-fixtures.json',config.synthetic_fixtures)).buffer));
    report.preprocessing=fixtures.preprocessing.valid.map(f=>test(f.name,()=>equal(encodeTexts(f.texts,mappings),f.expected)));
    report.preprocessing.push(...fixtures.preprocessing.invalid.map(f=>test(f.name,()=>rejects(()=>encodeTexts(f.texts,mappings)))));
    report.contract=contracts(mappings);
    if([...report.preprocessing,...report.contract].some(t=>!t.passed))throw Error('Preprocessing or input-contract gate failed');
    for(const model of ['FP32','B']){
      const m=report.models[model]={cases:{},structural:[],repeats:{},timing:{},errors:[]};const raw={};let session;
      try{
        status.textContent=`Loading ${model}`;const loaded=await loadModel(model,config);session=loaded.session;m.loading=loaded.loading;m.runtimeAlreadyInitialized=model==='B';
        for(const c of fixtures.cases){try{status.textContent=`${model}: ${c.id}`;const start=performance.now(),values=await infer(session,c.ids,c.mask),ms=performance.now()-start;raw[c.id]=values;m.cases[c.id]={shape:[c.ids.length,c.ids[0].length],firstPassMs:ms,metrics:diff(c.cpu[model],values),logits:values};}catch(e){m.errors.push({phase:'case',id:c.id,error:String(e)});}}
        for(const relation of fixtures.structural){const a=raw[relation.reference],b=raw[relation.candidate];if(a&&b)m.structural.push({...relation,metrics:diff(relation.reference_indices.map(i=>a[i]),relation.candidate_indices.map(i=>b[i]))});}
        for(const id of fixtures.repeat_cases){const c=fixtures.cases.find(x=>x.id===id);if(raw[id]){const next=await infer(session,c.ids,c.mask);m.repeats[id]={bitwiseEqual:raw[id].every((r,i)=>r.every((v,j)=>Object.is(v,next[i][j]))),metrics:diff(raw[id],next)};}}
        for(const id of ['grid_1_512','grid_32_24']){const c=fixtures.cases.find(x=>x.id===id);if(raw[id])m.timing[id]=await timing(session,c);}
        m.completed=Object.keys(raw).length;
      }catch(e){m.errors.push({phase:'model',error:String(e),stack:e.stack});}finally{if(session)await session.release();}
    }
    for(const c of fixtures.cases){const a=report.models.FP32?.cases[c.id],b=report.models.B?.cases[c.id];if(a&&b)report.browser_B_vs_browser_FP32[c.id]=diff(a.logits,b.logits);}
    if(report.models.B?.completed===20&&report.models.FP32?.completed===20)report.demo=await demoSmoke();
  }catch(e){report.errors.push({error:String(e),stack:e.stack});}
  report.resourceUrls=performance.getEntriesByType('resource').map(e=>e.name);
  status.textContent='Synthetic checks complete; exporting local evidence.';
  const token=new URLSearchParams(location.search).get('token');
  const response=await fetch('/synthetic-result/'+encodeURIComponent(token),{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(report)});
  if(!response.ok)throw Error('Evidence export failed');status.textContent='Synthetic evidence exported.';
}
run().catch(e=>{status.textContent=String(e);console.error(e);});
