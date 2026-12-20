// Presentation layer only; keep the frozen preprocessing and runtime unchanged.
import {encodeTexts, prepareText, rank, MAX_LENGTH} from './preprocessing.mjs';

export const MODELS = Object.freeze({
  B: {name: 'ONNX INT8 B', role: 'Deployment model', size: '0.89 MB'},
  FP32: {name: 'ONNX FP32', role: 'Reference model', size: '3.00 MB'}
});
export const EXAMPLES = Object.freeze({
  ron: "În ultimii ani, tehnologia a schimbat modul în care comunicăm și învățăm. În fiecare dimineață, oamenii citesc știrile, discută despre evenimentele recente și descoperă idei noi din întreaga lume.",
  zho: "随着科技的发展，人们获取信息和交流思想的方式发生了很大的变化。每天早晨，许多人都会阅读新闻，了解世界各地发生的事情。通过互联网，我们可以学习新的知识，也可以与不同文化背景的人分享自己的观点。",
  eng: "Technology has changed the way people communicate, learn, and share ideas. Every morning, millions of readers explore the latest news, discover new perspectives, and discuss important events with friends and colleagues.",
  fra: "Ces dernières années, les technologies numériques ont profondément transformé notre manière de communiquer et d’apprendre. Chaque matin, de nombreuses personnes consultent les nouvelles, découvrent des idées et échangent leurs impressions avec leurs collègues.",
  deu: "Die digitale Technologie hat verändert, wie Menschen miteinander kommunizieren und neue Dinge lernen. Jeden Morgen lesen viele Menschen die Nachrichten, informieren sich über aktuelle Ereignisse und tauschen ihre Gedanken mit Freunden und Kollegen aus.",
  ell: "Τα τελευταία χρόνια, η τεχνολογία έχει αλλάξει τον τρόπο με τον οποίο επικοινωνούμε και μαθαίνουμε. Κάθε πρωί, πολλοί άνθρωποι διαβάζουν τις ειδήσεις, ενημερώνονται για τις εξελίξεις και συζητούν νέες ιδέες με τους φίλους τους.",
  ita: "Negli ultimi anni, la tecnologia ha cambiato il modo in cui comunichiamo e impariamo. Ogni mattina molte persone leggono le notizie, scoprono nuove prospettive e discutono degli eventi più importanti con amici e colleghi.",
  jpn: "近年、デジタル技術の発展によって、人々のコミュニケーションや学習の方法が大きく変わりました。毎朝、多くの人がニュースを読み、世界で起きている出来事を知り、新しい知識や考え方を共有しています。",
  spa: "En los últimos años, la tecnología ha cambiado nuestra manera de comunicarnos y aprender. Cada mañana, muchas personas leen las noticias, descubren nuevas perspectivas y conversan con amigos y compañeros sobre los acontecimientos más importantes."
});
export const THEME_KEY = 'language-identification-theme';
export function readTheme(storage) {
  try { return storage?.getItem(THEME_KEY) === 'light' ? 'light' : 'dark'; }
  catch { return 'dark'; }
}
export function storeTheme(storage, theme) {
  try { storage?.setItem(THEME_KEY, theme); } catch { /* Optional preference only. */ }
}
export function languageName(code, names) {
  return typeof names[code] === 'string' && Object.hasOwn(names, code) && names[code].trim() ? names[code] : code;
}
export function modelsFor(mode) {
  if (mode === 'compare') return ['B', 'FP32'];
  if (Object.hasOwn(MODELS, mode)) return [mode];
  throw new Error('Invalid inference mode');
}
export function measureText(text) {
  try { const prepared = prepareText(text); return {length: prepared.normalizedLength, truncated: prepared.normalizedLength > MAX_LENGTH, valid: true}; }
  catch (error) { return {length: 0, truncated: false, valid: false, error: error.message}; }
}
export function topFive(logits, mappings) {
  return rank(logits).map(i => ({code: mappings.labelOf(i), logit: logits[i]}));
}
export function scaleFor(rows) {
  // A symmetric, shared signed scale. Zero is always centered; all-zero
  // predictions still receive a visible non-degenerate axis.
  const peak = Math.max(0, ...rows.map(row => Math.abs(row.logit)));
  return peak === 0 ? 1 : Math.ceil(peak);
}
export function barGeometry(value, scale, signed = true) {
  if (!Number.isFinite(value) || !Number.isFinite(scale) || scale <= 0 || Math.abs(value) > scale) throw new Error('Invalid signed bar');
  if (!signed) {
    if (value < 0) throw new Error('Negative logit on a nonnegative axis');
    return {left:0,width:value/scale*100};
  }
  const width = Math.abs(value) / scale * 50;
  return {left: value < 0 ? 50 - width : 50, width};
}
export function chartScale(rows) {
  return {scale:scaleFor(rows),signed:rows.some(row=>row.logit<0)};
}
export function agreementFor(results) {
  return results.B && results.FP32 ? results.B.rows[0].code === results.FP32.rows[0].code : null;
}

// Serialize actual WASM calls on the single-threaded runtime. Changing the
// input/mode invalidates all callbacks from an older request, including errors.
export function createRunner({getState, getModel, predict, now = () => performance.now()}) {
  let generation = 0, queue = Promise.resolve();
  function invalidate() { generation++; }
  function run(text, mode, emit) {
    const id = ++generation, models = modelsFor(mode);
    const current = () => id === generation;
    const publish = event => { if (current()) emit(event); };
    const execute = async () => {
      if (!current()) return;
      try {
        publish({type:'prepare'});
        const state = await getState();
        if (!current()) return;
        const input = encodeTexts([text], state.mappings);
        for (const model of models) {
          if (!current()) return;
          try {
            publish({type:'loading', model});
            const loaded = await getModel(model, state.config);
            if (!current()) return;
            publish({type:'running', model});
            const start = now();
            const [logits] = await predict(loaded.session, input.ids, input.mask);
            const elapsed = now() - start;
            if (!current()) return;
            publish({type:'result', model, result:{rows:topFive(logits, state.mappings), elapsed, length:input.ids[0].length}});
          } catch (error) {
            publish({type:'model-error', model, error:error.message});
          }
        }
      } catch (error) {
        publish({type:'input-error', error:error.message});
      } finally {
        publish({type:'complete'});
      }
    };
    queue = queue.then(execute, execute);
    return queue;
  }
  return {run, invalidate};
}

export async function startDemo(names, runtime = null) {
  const $ = id => document.getElementById(id);
  const el = (tag, cls, text) => {
    const element = document.createElement(tag);
    if (cls) element.className = cls;
    if (text !== undefined) element.textContent = text;
    return element;
  };
  const button = $('predict'), input = $('text'), grid = $('results');
  let storage;
  try { storage = window.localStorage; } catch { /* Storage may be disabled. */ }
  const themeButtons = [...document.querySelectorAll('[data-theme-choice]')];
  function applyTheme(theme) {
    document.documentElement.dataset.theme = theme;
    for (const item of themeButtons) item.setAttribute('aria-pressed',String(item.dataset.themeChoice===theme));
  }
  applyTheme(readTheme(storage));
  for (const item of themeButtons) item.addEventListener('click', () => {
    const theme = item.dataset.themeChoice;
    applyTheme(theme); storeTheme(storage, theme);
  });
  let statePromise, runtimePromise, mode = 'B', active = false, cards = {}, results = {}, failures = 0;
  const sessions = new Map();
  function getRuntime() {
    // Defer runtime loading until a user requests inference so the interface
    // remains operable and can show a readable error if the runtime is absent.
    runtimePromise ||= (runtime ? Promise.resolve(runtime) : import('./runtime.mjs')).catch(error => {
      runtimePromise = null; throw error;
    });
    return runtimePromise;
  }
  function getState() {
    statePromise ||= (async () => {
      const response = await fetch('/config.json', {cache:'no-store'});
      if (!response.ok) throw new Error('Configuration unavailable');
      const config = await response.json();
      const api = await getRuntime();
      return {config, mappings:await api.loadMappings(config)};
    })().catch(error => { statePromise = null; throw error; });
    return statePromise;
  }
  async function getModel(model, config) {
    if (!sessions.has(model)) {
      const api = await getRuntime();
      sessions.set(model, api.loadModel(model, config).catch(error => { sessions.delete(model); throw error; }));
    }
    return sessions.get(model);
  }
  const runner = createRunner({getState, getModel, predict:async (...args) => (await getRuntime()).infer(...args)});
  function updateCounter() {
    const info = measureText(input.value);
    $('counter').textContent = info.length + ' / ' + MAX_LENGTH;
    $('warning').textContent = info.truncated ? 'Only the first 512 code points will be used.' :
      (!info.valid && info.error !== 'Empty normalized input' ? info.error : '');
    button.disabled = active || !info.valid;
    return info;
  }
  const exampleButtons = [...document.querySelectorAll('[data-example]')];
  function updateExamples() {
    for (const item of exampleButtons) item.setAttribute('aria-pressed',String(input.value===EXAMPLES[item.dataset.example]));
  }
  function setStatus(message, visible = true) {
    $('status').textContent = message;
    $('status').classList.toggle('visually-hidden',!visible);
  }
  function reset() {
    runner.invalidate(); active = false; cards = {}; results = {}; failures = 0;
    grid.replaceChildren(); grid.hidden = true; $('empty').hidden = false; $('agreement').hidden = true;
    const info = updateCounter(); updateExamples();
    setStatus(info.valid ? 'Ready to identify.' : 'Enter text or choose an example.',false);
  }
  function makeCard(model) {
    const meta = MODELS[model], card = el('article','result-card');
    card.dataset.model = model;
    const header = el('div','card-header'), heading = el('div');
    heading.append(el('h3','',meta.name), el('p','card-meta',(model==='B' ? 'Deployment' : 'Reference') + ' · ' + meta.size));
    const time = el('span','time');
    header.append(heading,time);
    const body = el('div','card-state','Waiting…'); body.setAttribute('role','status');
    card.append(header,body); grid.append(card);
    return {card, body, time};
  }
  function setCardState(model, text, failed = false) {
    const body = cards[model].body;
    body.className = 'card-state' + (failed ? ' error' : '');
    body.setAttribute('role','status'); body.textContent = text;
  }
  function renderResults() {
    const {scale,signed} = chartScale(Object.values(results).flatMap(result => result.rows));
    for (const [model,result] of Object.entries(results)) {
      const {body,time}=cards[model], first=result.rows[0];
      time.textContent = 'Inference · ' + result.elapsed.toFixed(1) + ' ms';
      time.title = 'Local inference time (model loading excluded)';
      body.className = 'card-content'; body.removeAttribute('role');
      const winner=el('div','winner');
      winner.append(el('span','language-name',languageName(first.code,names)),el('span','code',first.code));
      const title=el('div','chart-title');
      title.append(el('span','','Top-5 languages'),el('span','',mode==='compare' ? 'Logits · shared scale' : 'Logits'));
      const axis=el('div','axis');
      const labels=el('div','axis-labels'+(signed?' signed':''));
      if (signed) labels.append(el('span','',String(-scale)));
      labels.append(el('span','','0'),el('span','',String(scale)));
      axis.append(labels);
      const list=el('ol','rank-list');
      for (const [index,row] of result.rows.entries()) {
        const li=el('li','rank-row'), label=el('span','rank-label',languageName(row.code,names));
        label.title=row.code;
        const number=el('span','rank-number',String(index+1).padStart(2,'0'));
        number.setAttribute('aria-hidden','true');
        const track=el('div','track'+(signed?' signed':'')), bar=el('span','bar'), geometry=barGeometry(row.logit,scale,signed);
        track.setAttribute('aria-hidden','true');
        bar.style.left=geometry.left+'%'; bar.style.width=geometry.width+'%';
        track.append(bar);
        li.append(number,label,el('span','score',row.logit.toFixed(3)),track); list.append(li);
      }
      body.replaceChildren(winner,title,axis,list);
    }
    const match=agreementFor(results), badge=$('agreement');
    badge.hidden=mode!=='compare' || match===null;
    if (match!==null) {
      badge.classList.toggle('different',!match);
      badge.textContent=match ? '✓ Same top prediction' : 'Different top predictions';
    }
  }
  input.addEventListener('input',reset);
  for (const item of document.querySelectorAll('[data-mode]')) item.addEventListener('click', () => {
    if (mode===item.dataset.mode) return;
    mode=item.dataset.mode;
    for (const other of document.querySelectorAll('[data-mode]')) other.setAttribute('aria-pressed',String(other===item));
    reset();
  });
  for (const item of exampleButtons) item.addEventListener('click', () => {
    input.value=EXAMPLES[item.dataset.example]; reset(); input.focus();
  });
  $('clear').addEventListener('click', () => { input.value=''; reset(); input.focus(); });
  button.addEventListener('click', () => {
    if (active || !measureText(input.value).valid) return;
    reset(); active=true; updateCounter();
    const models=modelsFor(mode);
    grid.dataset.count=String(models.length); grid.hidden=false; $('empty').hidden=true;
    for (const model of models) cards[model]=makeCard(model);
    runner.run(input.value,mode,event => {
      switch (event.type) {
        case 'prepare': setStatus('Preparing input…'); break;
        case 'loading': setCardState(event.model,'Loading / verifying model…'); break;
        case 'running': setCardState(event.model,'Running local inference…'); break;
        case 'result': results[event.model]=event.result; renderResults(); break;
        case 'model-error': failures++; setCardState(event.model,'Unable to run: '+event.error,true); break;
        case 'input-error':
          failures=models.length;
          for (const model of models) setCardState(model,'Unable to run: '+event.error,true);
          break;
        case 'complete':
          active=false; updateCounter();
          setStatus(failures ? 'Completed with errors.' : 'Completed locally · '+Object.values(results)[0].length+' code points used',Boolean(failures));
          break;
      }
    });
  });
  reset();
}
