import {encodeTexts,rank} from './preprocessing.mjs';
import {loadMappings,loadModel,infer} from './runtime.mjs';

const $=id=>document.getElementById(id);
const button=$('predict'),status=$('status');
let state, cached;
const invalidate=()=>{
  $('result').hidden=true;
  status.textContent='Input or model changed. Identify language to update the prediction.';
};
$('text').addEventListener('input',invalidate);
$('model').addEventListener('change',invalidate);
async function initialize() {
  const res=await fetch('/config.json',{cache:'no-store'});
  if(!res.ok)throw new Error('Configuration unavailable');
  const config=await res.json(), mappings=await loadMappings(config); return {config,mappings};
}
button.addEventListener('click',async()=>{
  button.disabled=true; $('result').hidden=true; $('model').disabled=true; $('text').disabled=true;
  try {
    state ||= await initialize();
    const model=$('model').value, input=encodeTexts([$('text').value],state.mappings);
    if(cached?.name!==model){status.textContent='Loading and verifying model…';if(cached){await cached.session.release();cached=null;}cached={name:model,...await loadModel(model,state.config)};}
    status.textContent='Running local inference…';const start=performance.now();
    const [logits]=await infer(cached.session,input.ids,input.mask),elapsed=performance.now()-start, top=rank(logits);
    $('label').textContent=state.mappings.labelOf(top[0]);
    $('details').textContent=`${model} · ${input.ids[0].length} code points · ${elapsed.toFixed(2)} ms inference`;
    $('rank').replaceChildren(...top.map(i=>{const li=document.createElement('li');li.textContent=`${state.mappings.labelOf(i)} — ${logits[i].toFixed(3)}`;return li;}));
    $('result').hidden=false;status.textContent=input.prepared[0].normalizedLength>512?'Completed locally; input truncated to 512 code points.':'Completed locally.';
  }catch(error){status.textContent=`Unable to classify: ${error.message}`;}finally{button.disabled=false;$('model').disabled=false;$('text').disabled=false;}
});
