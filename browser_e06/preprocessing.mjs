// Frozen WiLI character preprocessing; no learned state in the browser.
export const MAX_LENGTH=512, VOCAB_SIZE=10363, CLASSES=235;
// Matches CPython 3.12 str.isspace(), not ECMAScript whitespace.
const whitespace=/[\u0009-\u000d\u001c-\u0020\u0085\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]+/gu;
export function prepareText(text) {
  if(typeof text!=='string') throw new TypeError('Expected text');
  const normalized=text.normalize('NFC').replace(whitespace,' ').replace(/^ +| +$/g,'');
  // JS permits lone UTF-16 surrogates, while the frozen Python path rejects them.
  const points=Array.from(normalized);
  if(points.some(c=>c.length===1 && c.charCodeAt(0)>=0xd800 && c.charCodeAt(0)<=0xdfff)) throw new Error('Invalid Unicode surrogate');
  if(!points.length) throw new Error('Empty normalized input');
  return {normalized, prefix:points.slice(0,MAX_LENGTH).join(''), normalizedLength:points.length};
}
export function createMappings(vocabulary,encoder) {
  const tokens=vocabulary?.id_to_token, labels=encoder?.id_to_label;
  if(vocabulary?.schema_version!==1 || encoder?.schema_version!==1 || !Array.isArray(tokens) || tokens.length!==VOCAB_SIZE ||
    tokens[0]!=='[PAD]' || tokens[1]!=='[UNK]' || new Set(tokens).size!==tokens.length ||
    tokens.slice(2).some(t=>typeof t!=='string'||Array.from(t).length!==1)||
    !Array.isArray(labels)||labels.length!==CLASSES||new Set(labels).size!==CLASSES||labels.some(l=>typeof l!=='string'||!l)||!labels.includes('nan')) throw new Error('Invalid frozen mappings');
  const map=new Map(tokens.map((t,i)=>[t,i]));
  return Object.freeze({idOf:c=>map.get(c)??1, labelOf:i=>{if(!Number.isInteger(i)||i<0||i>=CLASSES)throw new Error('Class ID out of range');return labels[i];}, tokens:Object.freeze([...tokens]),labels:Object.freeze([...labels])});
}
export function encodeTexts(texts,mappings) {
  if(!Array.isArray(texts)||!texts.length)throw new Error('Expected nonempty text batch');
  const prepared=texts.map(prepareText), rows=prepared.map(p=>Array.from(p.prefix,c=>mappings.idOf(c)));
  const width=Math.max(...rows.map(r=>r.length));
  const ids=rows.map(r=>[...r,...Array(width-r.length).fill(0)]), mask=ids.map(r=>r.map(v=>v!==0));
  validateInputs(ids,mask); return {prepared,ids,mask};
}
export function validateInputs(ids,mask) {
  if(!Array.isArray(ids)||!Array.isArray(mask)||!ids.length||ids.length!==mask.length||!Array.isArray(ids[0])) throw new Error('Expected matching rank-two arrays');
  const length=ids[0].length;
  if(length<1||length>MAX_LENGTH)throw new Error('Sequence length outside 1–512');
  for(let i=0;i<ids.length;i++) {
    if(!Array.isArray(ids[i])||!Array.isArray(mask[i])||ids[i].length!==length||mask[i].length!==length)throw new Error('Ragged inputs');
    let active=false;
    for(let j=0;j<length;j++) {
      const id=ids[i][j], valid=mask[i][j];
      if(!Number.isInteger(id)||id<0||id>=VOCAB_SIZE||typeof valid!=='boolean'||valid!==(id!==0))throw new Error('Invalid token or PAD mask');
      active ||= valid;
    }
    if(!active)throw new Error('Entirely PAD row');
  }
  return [ids.length,length];
}
export function rank(logits,k=5) {
  if(logits.length!==CLASSES||Array.from(logits).some(x=>!Number.isFinite(x)))throw new Error('Invalid logits');
  return Array.from(logits,(_,i)=>i).sort((a,b)=>logits[b]-logits[a]||a-b).slice(0,k);
}
