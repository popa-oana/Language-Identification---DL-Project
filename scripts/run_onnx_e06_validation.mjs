// Private, validation-only loopback evidence server; no remote prediction service.
import http from 'node:http';
import {randomUUID,createHash} from 'node:crypto';
import {readFileSync,writeFileSync,mkdirSync,existsSync,statSync} from 'node:fs';
import {resolve,join,extname,relative} from 'node:path';

const args=process.argv.slice(2), option=n=>args[args.indexOf(n)+1];
if(!args.includes('--authorize-validation')||!args.includes('--bundle')||!args.includes('--browser'))throw Error('Explicit validation authorization, bundle and browser required');
const bundle=resolve(option('--bundle')), browser=option('--browser');
if(!['Chrome','Edge'].includes(browser))throw Error('Expected Chrome or Edge');
const models=args.includes('--model')?[option('--model')]:['FP32','B'];
if(models.some(m=>!['FP32','B'].includes(m)))throw Error('Unknown model');
const configBytes=readFileSync(join(bundle,'config.json')),config=JSON.parse(configBytes);
if(config.scope!=='validation'||config.samples!==23276||config.classes!==235)throw Error('Unexpected scope');
const sha=b=>createHash('sha256').update(b).digest('hex');
function verify(path,ref){const b=readFileSync(join(bundle,path));if(b.length!==ref.size_bytes||sha(b)!==ref.sha256)throw Error('Fingerprint mismatch: '+path);return b;}
for(const [folder,items] of [['assets',config.assets],['runtime',config.runtime_assets]])for(const [name,ref] of Object.entries(items))verify(folder+'/'+name,ref);
const chunks=new Map([...config.chunks,config.benchmark].map(e=>[e.name,e]));
for(const [name,ref] of chunks)verify('inputs/'+name,ref);
const token=randomUUID(), base='/private/'+token;
const out=join(bundle,'evidence',browser);mkdirSync(out,{recursive:true});
for(const m of models)mkdirSync(join(out,m)); // refuse to overwrite any existing attempt
let current=0,ended=false,failed=false;
const expectedFiles=new Map();
for(const size of [1,32])for(const entry of config.chunks)expectedFiles.set(`bs${size}-${String(entry.start).padStart(5,'0')}.f32`,entry.count*235*4);
for(const name of ['composition-mixed.f32','composition-singleton.f32'])expectedFiles.set(name,1000*235*4);
const routes=new Map(['validation.html','validation.mjs','runtime.mjs','preprocessing.mjs','style.css'].map(n=>['/'+n,n]));
for(const [folder,items] of [['assets',config.assets],['runtime',config.runtime_assets]])for(const n of Object.keys(items))routes.set('/'+folder+'/'+n,folder+'/'+n);
const mime={'.html':'text/html; charset=utf-8','.mjs':'text/javascript; charset=utf-8','.css':'text/css; charset=utf-8','.json':'application/json; charset=utf-8','.wasm':'application/wasm'};
const identity=ua=>browser==='Edge'?ua.includes('Edg/'):ua.includes('Chrome/')&&!ua.includes('Edg/');
const requests=[];
const server=http.createServer(async(req,res)=>{
 const path=new URL(req.url,'http://127.0.0.1').pathname,ua=String(req.headers['user-agent']||'');
 const finish=(code,body,type='text/plain',headers={})=>{
  res.writeHead(code,{'Content-Type':type,'Cache-Control':'no-store','X-Content-Type-Options':'nosniff',
   'Content-Security-Policy':"default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; connect-src 'self'; worker-src 'self' blob:; style-src 'self'; object-src 'none'; form-action 'none'; base-uri 'none'",
   'Cross-Origin-Opener-Policy':'same-origin','Cross-Origin-Embedder-Policy':'require-corp',...headers});
  res.end(body);
  requests.push({method:req.method,path:path.replace(token,'<token>'),status:code});
 };
 try{
  if(!identity(ua))return finish(403,'Open in the requested native browser');
  if(req.method==='GET'&&routes.has(path)){const relative=routes.get(path);return finish(200,readFileSync(join(bundle,relative)),mime[extname(relative)]||'application/octet-stream');}
  if(!ended&&req.method==='GET'&&path===base+'/config.json')return finish(200,configBytes,mime['.json'],{'X-Expected-Browser':browser});
  if(!ended&&req.method==='GET'&&path.startsWith(base+'/inputs/')){
   const name=path.slice((base+'/inputs/').length);if(!chunks.has(name))return finish(404,'Unknown input');
   return finish(200,verify('inputs/'+name,chunks.get(name)),mime['.json']);
  }
  if(!ended&&req.method==='POST'&&(path.startsWith(base+'/evidence/')||path.startsWith(base+'/failure/'))){
   const parts=path.slice(base.length+1).split('/'),[kind,model,name]=parts;
   if(model!==models[current])return finish(409,'Unexpected graph');
   if(kind==='failure'){
    const blocks=[];let total=0;for await(const b of req){total+=b.length;if(total>65536)throw Error('Oversized failure');blocks.push(b);}
    writeFileSync(join(out,model,'failure.json'),Buffer.concat(blocks),{flag:'wx'});
    finish(200,'Failure recorded');failed=true;ended=true;console.log('FAILED',browser,model);return;
   }
   const report=name==='report.json',limit=report?1024*1024:expectedFiles.get(name);
   if(!limit)return finish(404,'Unexpected output name');
   const blocks=[];let total=0;for await(const b of req){total+=b.length;if(total>limit)throw Error('Oversized evidence');blocks.push(b);}
   const data=Buffer.concat(blocks);
   if(report){
    const r=JSON.parse(data);
    if(r.model!==model||r.runtime!==browser||r.scope!=='validation'||r.samples!==config.samples||r.config_sha256!==sha(configBytes)||r.environment.userAgent!==ua||r.errors.length||r.benchmark_ids_sha256!==config.benchmark_ids_sha256)throw Error('Invalid browser report');
    if(!r.preprocessing.normalized_hashes_and_token_ids_checked||r.environment.version!=='1.23.2'||r.environment.numThreads!==1||r.environment.provider!=='wasm'||!r.environment.simd)throw Error('Invalid runtime/preprocessing evidence');
    for(const [file,size] of expectedFiles)if(statSync(join(out,model,file)).size!==size)throw Error('Missing/invalid output '+file);
    writeFileSync(join(out,model,name),data,{flag:'wx'});
    current++;ended=current===models.length;
    console.log('COMPLETE',browser,model);
    return finish(200,JSON.stringify({nextModel:ended?null:models[current]}),mime['.json']);
   }
   if(data.length!==limit)throw Error('Wrong logit dimensions');
   writeFileSync(join(out,model,name),data,{flag:'wx'});
   if(name.startsWith('bs')&&Number(name.split('-')[1].split('.')[0])%2048===0)console.log(browser,model,name);
   return finish(200,'Saved');
  }
  return finish(404,'Not found');
 }catch(e){console.error(String(e));return finish(500,String(e));}
});
await new Promise((ok,fail)=>{server.once('error',fail);server.listen(0,'127.0.0.1',ok);});
console.log(`Open in native ${browser}: http://127.0.0.1:${server.address().port}/validation.html?token=${token}&model=${models[0]}`);
const deadline=Date.now()+60*60*1000;
while(!ended&&Date.now()<deadline)await new Promise(r=>setTimeout(r,2000));
writeFileSync(join(out,'run-'+models.join('-')+'-requests.json'),JSON.stringify({browser,models,completed:current,failed,timedOut:!ended,requests},null,2)+'\n',{flag:'wx'});
server.close();console.log(ended&&!failed?'Finished':'Stopped with incomplete evidence');
if(!ended||failed)process.exitCode=1;
