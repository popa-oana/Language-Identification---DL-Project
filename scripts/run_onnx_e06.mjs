// Serve the prepared private bundle on loopback; test installed browsers in disposable profiles.
import http from 'node:http';
import {readFileSync,writeFileSync,mkdirSync,existsSync,createWriteStream} from 'node:fs';
import {join,resolve,extname} from 'node:path';
import {createHash,randomUUID} from 'node:crypto';
import {spawn} from 'node:child_process';

const args=process.argv.slice(2), option=n=>args[args.indexOf(n)+1];
if(!args.includes('--bundle')||(!args.includes('--run')&&!args.includes('--serve')))throw Error('Usage: node scripts/run_onnx_e06.mjs --bundle <external directory> --run|--serve [--port 0]');
const bundle=resolve(option('--bundle')), manual=args.includes('--manual'),testing=args.includes('--run')||manual, config=JSON.parse(readFileSync(join(bundle,'config.json'),'utf8'));
const hash=b=>createHash('sha256').update(b).digest('hex');
function verified(path,ref){const b=readFileSync(join(bundle,path));if(b.length!==ref.size_bytes||hash(b)!==ref.sha256)throw Error('Integrity mismatch: '+path);}
if(config.scope!=='synthetic only'||config.freeze_sha256!=='b02ed575555b7e8eee5107cd572600a64f9dda627bb409ef71b22e5110a7528e')throw Error('Wrong freeze');
for(const [n,r] of Object.entries(config.assets))verified('assets/'+n,r);
for(const [n,r] of Object.entries(config.runtime_assets))verified('runtime/'+n,r);
verified('synthetic-fixtures.json',config.synthetic_fixtures);verified('operator_inventory.json',config.operator_inventory);
const evidenceName=args.includes('--evidence')?option('--evidence'):'browser-evidence';if(!/^browser-evidence(?:-[a-zA-Z0-9-]+)?$/.test(evidenceName))throw Error('Invalid evidence directory name');
const evidence=join(bundle,evidenceName);if(testing)mkdirSync(evidence,{recursive:false});
const routes=new Map([['/','index.html'],['/style.css','style.css'],['/demo.mjs','demo.mjs'],['/preprocessing.mjs','preprocessing.mjs'],['/runtime.mjs','runtime.mjs'],['/config.json','config.json']]);
for(const n of Object.keys(config.assets))routes.set('/assets/'+n,'assets/'+n);
for(const n of Object.keys(config.runtime_assets))routes.set('/runtime/'+n,'runtime/'+n);
if(testing)for(const n of ['synthetic.html','synthetic.mjs','synthetic-fixtures.json'])routes.set('/'+n,n);
const types={'.html':'text/html; charset=utf-8','.css':'text/css; charset=utf-8','.mjs':'text/javascript; charset=utf-8','.json':'application/json; charset=utf-8','.wasm':'application/wasm','.onnx':'application/octet-stream'};
let active=null, requests=[];
const server=http.createServer(async(req,res)=>{
  const path=new URL(req.url,'http://127.0.0.1').pathname;
  const finish=(status,body,type='text/plain')=>{res.writeHead(status,{'Content-Type':type,'Cache-Control':'no-store','X-Content-Type-Options':'nosniff','Content-Security-Policy':"default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; connect-src 'self'; worker-src 'self' blob:; style-src 'self'; frame-src 'self'; object-src 'none'; form-action 'none'; base-uri 'none'",'Cross-Origin-Opener-Policy':'same-origin','Cross-Origin-Embedder-Policy':'require-corp'});res.end(body);if(testing)requests.push({method:req.method,path,status});};
  try{
    if(req.method==='GET'&&routes.has(path)){const relative=routes.get(path);return finish(200,readFileSync(join(bundle,relative)),types[extname(relative)]||'application/octet-stream');}
    if(testing&&active&&req.method==='POST'&&path===`/synthetic-result/${active.token}`){
      let total=0;const chunks=[];for await(const chunk of req){total+=chunk.length;if(total>8*1024*1024)throw Error('Evidence too large');chunks.push(chunk);}
      const report=JSON.parse(Buffer.concat(chunks).toString('utf8'));writeFileSync(join(evidence,active.name+'.json'),JSON.stringify(report,null,2)+'\n',{flag:'wx'});finish(200,'Saved');active.resolve(report);return;
    }
    return finish(404,'Not found');
  }catch(e){return finish(500,String(e));}
});
await new Promise((ok,fail)=>{server.once('error',fail);server.listen(args.includes('--port')?Number(option('--port')):0,'127.0.0.1',ok);});
const base=`http://127.0.0.1:${server.address().port}`;console.log('Loopback server:',base);
if(!testing){console.log('Open the URL for the local demo. No prediction POST endpoint exists in this mode. Stop with Ctrl+C.');await new Promise(()=>{});}
if(manual){
  const name=option('--manual');if(!['Chrome','Edge','Firefox','InApp'].includes(name))throw Error('Unknown browser');
  const token=randomUUID();let timer;
  try{
    const report=await new Promise((ok,fail)=>{active={name,token,resolve:ok};console.log('Open this synthetic-only URL in '+name+': '+base+'/synthetic.html?token='+token);timer=setTimeout(()=>fail(Error('No report within 240 seconds')),240000);});
    console.log(name,'report received:',JSON.stringify({environment:report.environment,completed:Object.fromEntries(Object.entries(report.models||{}).map(([m,v])=>[m,v.completed??0])),demo:report.demo,errors:report.errors}));
    writeFileSync(join(evidence,'run_summary.json'),JSON.stringify({scope:'synthetic only',browsers:{[name]:{status:'report_received',environment:report.environment,completed:Object.fromEntries(Object.entries(report.models||{}).map(([m,v])=>[m,v.completed??0])),demo:report.demo,errors:report.errors}}},null,2)+'\n',{flag:'wx'});
  }catch(e){console.log(String(e));writeFileSync(join(evidence,'run_summary.json'),JSON.stringify({scope:'synthetic only',browsers:{[name]:{status:'not_verified',error:String(e)}}},null,2)+'\n',{flag:'wx'});}
  finally{clearTimeout(timer);active=null;writeFileSync(join(evidence,name+'-requests.json'),JSON.stringify(requests,null,2)+'\n',{flag:'wx'});server.close();}
  process.exit(0);
}
const browsers={Chrome:'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',Edge:'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',Firefox:'C:\\Program Files\\Mozilla Firefox\\firefox.exe'};
if(args.includes('--browser')){const name=option('--browser');if(!Object.hasOwn(browsers,name))throw Error('Unknown browser');for(const n of Object.keys(browsers))if(n!==name)delete browsers[n];}
const summary={server:base,browsers:{},scope:'synthetic only'};
for(const [name,exe] of Object.entries(browsers)){
  if(!existsSync(exe)){summary.browsers[name]={status:'unavailable',executable:exe};console.log(name,'unavailable');continue;}
  // Firefox has a distinct headless invocation; Chromium flags are never applied to it.
  requests=[];const token=randomUUID(),profile=join(evidence,'profile-'+name),url=`${base}/synthetic.html?token=${token}`;mkdirSync(profile);
  const log=createWriteStream(join(evidence,name+'.log'),{flags:'wx'});
  const launchArgs=name==='Firefox'?['-headless','-no-remote','-profile',profile,url]:['--headless=new','--disable-gpu','--disable-background-networking','--disable-component-update','--disable-extensions','--no-first-run','--no-default-browser-check','--user-data-dir='+profile,url];
  const child=spawn(exe,launchArgs,{windowsHide:true,stdio:['ignore','pipe','pipe']});child.stdout.pipe(log,{end:false});child.stderr.pipe(log,{end:false});
  let timer;
  try{
    const report=await new Promise((ok,fail)=>{active={name,token,resolve:ok};child.once('error',fail);child.once('exit',code=>fail(Error('Browser exited '+code)));timer=setTimeout(()=>fail(Error('No synthetic report within 180 seconds')),180000);});
    summary.browsers[name]={status:'report_received',environment:report.environment,completed:Object.fromEntries(Object.entries(report.models||{}).map(([m,v])=>[m,v.completed??0])),demo:report.demo,errors:report.errors};
    console.log(name,summary.browsers[name]);
  }catch(e){summary.browsers[name]={status:'not_verified',error:String(e),executable:exe};console.log(name,String(e));}
  finally{clearTimeout(timer);active=null;child.kill();log.end();writeFileSync(join(evidence,name+'-requests.json'),JSON.stringify(requests,null,2)+'\n',{flag:'wx'});}
}
writeFileSync(join(evidence,'run_summary.json'),JSON.stringify(summary,null,2)+'\n',{flag:'wx'});server.close();
