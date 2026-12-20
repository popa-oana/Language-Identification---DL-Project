// Same-origin integration test of the actual interactive demo. No real data.
const frame=document.getElementById('demo-frame'), status=document.getElementById('audit-status');
const tests=[], errors=[];
const check=(name,passed,evidence={})=>{
  tests.push({name,passed:Boolean(passed),...evidence});
  const item=document.createElement('li');item.textContent=`${passed?'PASS':'FAIL'}: ${name}`;document.getElementById('audit-results').append(item);
};
const wait=async(fn,ms=45000)=>{const end=performance.now()+ms;while(performance.now()<end){const result=fn();if(result)return result;await new Promise(r=>setTimeout(r,50));}throw Error('Timed out waiting for interactive demo');};
try {
  const d=await wait(()=>frame.contentDocument?.querySelector('#predict')&&frame.contentDocument.readyState==='complete'&&frame.contentDocument);
  const el=id=>d.getElementById(id);
  const read=()=>({status:el('status').textContent,hidden:el('result').hidden,rank:[...el('rank').children].map(x=>x.textContent),label:el('label').textContent,details:el('details').textContent,disabled:el('predict').disabled});
  const select=model=>{el('model').value=model;el('model').dispatchEvent(new Event('change',{bubbles:true}));};
  const edit=text=>{el('text').value=text;el('text').dispatchEvent(new Event('input',{bubbles:true}));};
  let busyInputUnlocked=false, observedBusy=0;
  const predict=async(text,model)=>{
    edit(text);select(model);el('predict').click();
    if(el('predict').disabled){observedBusy++;if(!el('text').disabled)busyInputUnlocked=true;}
    return wait(()=>{const r=read();return !r.disabled&&/Completed locally|Unable to classify/.test(r.status)?r:false;});
  };
  const clean=r=>!r.hidden&&r.rank.length===5&&new Set(r.rank.map(x=>x.split(' \u2014 ')[0])).size===5&&r.rank[0].startsWith(r.label+' \u2014 ')&&r.status.startsWith('Completed locally');
  const phrases=[
    ['Romanian','Ast\u0103zi merg la bibliotec\u0103 pentru a studia limba rom\u00e2n\u0103 \u0219i literatura.'],
    ['English','Today I am going to the library to read a book about history and science.'],
    ['French','Aujourd\u2019hui, je vais \u00e0 la biblioth\u00e8que pour \u00e9tudier la langue fran\u00e7aise.'],
    ['Greek','\u03a3\u03ae\u03bc\u03b5\u03c1\u03b1 \u03c0\u03b7\u03b3\u03b1\u03af\u03bd\u03c9 \u03c3\u03c4\u03b7 \u03b2\u03b9\u03b2\u03bb\u03b9\u03bf\u03b8\u03ae\u03ba\u03b7.'],
    ['Japanese','\u4eca\u65e5\u306f\u56f3\u66f8\u9928\u3078\u884c\u304d\u307e\u3059\u3002'],
    ['Mixed Unicode','Cafe\u0301, Bucure\u0219ti, \u4e2d\u6587, \u{1f600}, \u03ac']
  ];
  for(const model of ['B','FP32']){
    for(const [name,text] of phrases){const r=await predict(text,model);check(model+' '+name,clean(r),{result:r});}
    const n=await predict('Cafe\u0301 \u0219i rom\u00e2na',model),c=await predict('Caf\u00e9 \u0219i rom\u00e2na',model);
    check(model+' NFC equivalence',clean(n)&&clean(c)&&JSON.stringify(n.rank)===JSON.stringify(c.rank),{decomposed:n.rank,composed:c.rank});
    const prefix='a\u{1f600}'.repeat(256),exact=await predict(prefix,model),long=await predict(prefix+'rest',model);
    check(model+' 512 Unicode code-point truncation',clean(exact)&&clean(long)&&!exact.status.includes('truncated')&&long.status.includes('truncated')&&long.details.includes('512 code points')&&JSON.stringify(exact.rank)===JSON.stringify(long.rank),{exact:exact.details,long:long.details,status:long.status,exactRank:exact.rank,longRank:long.rank});
    const empty=await predict(' \t\n ',model);
    check(model+' empty input',empty.hidden&&!empty.disabled&&empty.status.includes('Empty normalized input'),{status:empty.status});
  }
  await predict(phrases[0][1],'FP32');edit('changed');
  check('edit invalidates stale prediction',read().hidden);
  await predict(phrases[1][1],'FP32');select('B');
  check('model change invalidates stale prediction',read().hidden);
  const option=d.createElement('option');option.value='audit-invalid-model';el('model').append(option);
  const bad=await predict(phrases[0][1],option.value);option.remove();
  check('invalid model error is visible and recoverable',bad.hidden&&!bad.disabled&&bad.status.startsWith('Unable to classify'),{status:bad.status});
  check('textarea locked during inference',observedBusy>0&&!busyInputUnlocked,{observedBusy});
  const recovered=await predict(phrases[0][1],'B');check('model reload after failure',clean(recovered),{result:recovered});
  const w=frame.contentWindow, button=el('predict').getBoundingClientRect(), model=el('model').getBoundingClientRect();
  check('360 px viewport without overflow',d.documentElement.scrollWidth<=w.innerWidth&&button.right<=w.innerWidth&&model.right<=w.innerWidth,{width:w.innerWidth,scrollWidth:d.documentElement.scrollWidth,buttonRight:button.right,modelRight:model.right});
  const resources=w.performance.getEntriesByType('resource').map(e=>({url:e.name,type:e.initiatorType}));
  check('demo resources remain on loopback',resources.length>0&&resources.every(r=>new URL(r.url).origin===location.origin&&!new URL(r.url).search),{resources});
} catch(error){errors.push(String(error));}
const report={scope:'authored synthetic UI only',environment:{userAgent:navigator.userAgent,platform:navigator.platform,crossOriginIsolated,hardwareConcurrency:navigator.hardwareConcurrency},models:{},demo:{tests},errors};
const token=new URLSearchParams(location.search).get('token');
try {
  const res=await fetch('/synthetic-result/'+token,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(report)});
  if(!res.ok)throw Error('Evidence export failed');
  status.textContent=`Evidence exported: ${tests.filter(t=>t.passed).length}/${tests.length} passed; ${errors.length} errors.`;
}catch(err){status.textContent=String(err);}
