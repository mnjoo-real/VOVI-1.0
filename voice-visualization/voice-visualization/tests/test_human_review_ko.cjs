const {test}=require('node:test'),assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm');
const lib=require('../frontend/human_review_ko.js');
const dataset=JSON.parse(fs.readFileSync('data/validation/milestone_5_7r_review_set.json','utf8'));
function harness(cache={}){
 const elements={};let output;
 function element(tag='div'){
  const e={tagName:tag.toUpperCase(),children:[],handlers:{},textContent:'',value:'',paused:true,hidden:false,
   append(...args){this.children.push(...args)},replaceChildren(){this.children=[];this.textContent=''},
   addEventListener(n,f){(this.handlers[n]??=[]).push(f)},fire(n){for(const f of this.handlers[n]||[])f()},dispatchEvent(event){this.fire(event.type)},
   click(){this.fire('click')},pause(){this.paused=true},play(){this.paused=false;return Promise.resolve()}};
  Object.defineProperty(e,'id',{set(id){elements[id]=e}});Object.defineProperty(e,'options',{get(){return this.children.filter(c=>c.tagName==='OPTION')}});return e;
 }
 for(const id of ['validation-status','event-audio','human-controls','human-judgment','legacy-judgment','preview-panel','category','note','save-judgment','annotation-status','audio-toggle','review-mode','metrics','comparison','reveal','progress','human-position','export','human-questions','event','review','event-title','event-context','category-help','target-context','clip-context','previous','next','tone-panel'])elements[id]=element();
 elements['review-mode'].value='blind';
 const context={document:{getElementById:id=>elements[id],querySelector:()=>element(),createElement:element,addEventListener(){}},location:{href:'http://localhost/frontend/validation.html?review=milestone_5_7r'},
  fetch:async()=>({ok:true,json:async()=>dataset}),localStorage:{getItem:k=>cache[k]||null,setItem:(k,v)=>cache[k]=v},
  URL:class extends URL{static createObjectURL(){return 'blob:test'}static revokeObjectURL(){}},Blob:class{constructor(parts){output=JSON.parse(parts.join(''))}},Date,Event:class{constructor(type){this.type=type}},module:{exports:{}}};
 vm.createContext(context);vm.runInContext(fs.readFileSync('frontend/human_review_ko.js','utf8'),context);
 return {elements,context,cache,output:()=>output};
}
function select(h,category){const event=dataset.events.find(e=>e.categories.includes(category));h.elements.event.value=event.event_id;h.elements.event.fire('change');return event;}
test('Korean labels/options are complete and source speech is not translated',()=>{
 for(const category of Object.keys(dataset.questions))for(const [key,options]of Object.entries(dataset.questions[category])){
  assert.match(lib.KO_QUESTIONS[key],/[가-힣]/);for(const option of options)assert.match(lib.koOption(key,option),/[가-힣]/);
 }
 assert.equal(lib.koOption('emphasis','clearly_emphasized'),'분명히 강조됨');assert.equal(lib.koOption('emphasis','not_emphasized'),'강조되지 않음');
 assert.equal(lib.koOption('extension','clearly_elongated'),'분명히 늘여 말함');
 const html=fs.readFileSync('frontend/validation.html','utf8');assert.match(html,/<html lang="ko">/);assert.doesNotMatch(html,/Human Listening|Previous|Export annotations|Raw values|Submit judgments/);
});
test('old completed storage is preserved and new review starts blank at event 1/56',async()=>{
 const old=JSON.parse(fs.readFileSync('data/validation/milestone_5_7_review_set.json','utf8'));
 const oldKey='vovi-human-5-7-'+old.dataset_id,cache={[oldKey]:JSON.stringify({dataset_id:old.dataset_id,position:55,completed:56,events:old.events.map(e=>({...e,judgments:{extension:'clearly_elongated'},note:'old note'}))})};
 const preserved=cache[oldKey],h=harness(cache);await h.context.initializeKoreanReview();
 assert.equal(cache[oldKey],preserved);assert.match(h.elements.progress.textContent,/검증 완료: 0 \/ 56/);assert.match(h.elements.progress.textContent,/남은 항목: 56/);
 assert.match(h.elements['human-position'].textContent,/현재 항목: 1/);assert.equal(h.elements.note.value,'');
 assert.ok(h.elements['human-questions'].children.filter(e=>e.tagName==='SELECT').every(e=>e.value===''));
 assert.ok(Object.keys(cache).some(k=>k.includes('milestone_5_7r')));
 assert.equal(h.elements['event-title'].textContent,dataset.events[0].word);
});
test('continuous F0 requires voicing first, reveal second, no inferred plausibility on no voice',async()=>{
 const h=harness();await h.context.initializeKoreanReview();const e=select(h,'continuous_only_f0');
 assert.match(h.elements.metrics.textContent,/숨겨/);assert.equal(h.elements['tone-panel'].hidden,true);
 assert.ok(!h.elements['human-questions'].children.some(x=>x.htmlFor==='human-f0_plausibility'));
 h.elements['human-clearly_voiced'].value='no';h.elements['human-clearly_voiced'].fire('change');h.elements['save-judgment'].click();
 assert.equal(h.elements.reveal.disabled,false);h.elements.reveal.click();
 assert.match(h.elements.comparison.textContent,/연속 추적 F0/);assert.equal(h.elements['human-f0_plausibility'].value,'');
 assert.equal(h.elements['tone-continuous'].disabled,false);assert.match(h.elements.progress.textContent,/완료: 0/);
 for(const [key,options]of Object.entries(Object.assign({},...e.categories.map(c=>dataset.questions[c])))){
  if(key==='clearly_voiced')continue;h.elements['human-'+key].value=options[0];h.elements['human-'+key].fire('change');
 }
 h.elements['save-judgment'].click();h.elements.export.click();const exported=h.output();
 assert.equal(exported.review_version,'milestone_5_7r');assert.equal(exported.UI_language,'ko');assert.equal(exported.workflow_version,'milestone_5_7r');assert.equal(exported.selected_unique,56);
 assert.equal(exported.events.length,1);assert.equal(exported.events[0].judgments.clearly_voiced,'no');assert.equal(exported.events[0].stages.pitch_values_revealed,true);
});
test('A/B estimates appear after voicing and algorithm identities only after comparison submission',async()=>{
 const h=harness();await h.context.initializeKoreanReview();const event=select(h,'f0_disagreement');
 assert.equal(h.elements.comparison.textContent,'');
 h.elements['human-clearly_voiced'].value='clearly';h.elements['human-clearly_voiced'].fire('change');h.elements['save-judgment'].click();h.elements.reveal.click();
 assert.match(h.elements.comparison.textContent,/추정값 A:/);assert.doesNotMatch(h.elements.comparison.textContent,/기존 구간별|연속 추적/);
 assert.equal(h.elements['tone-A'].disabled,false);assert.equal(h.elements['tone-B'].disabled,false);
 assert.equal(h.elements.reveal.disabled,true);
 for(const [key,options]of Object.entries(Object.assign({},...event.categories.map(c=>dataset.questions[c]))))if(key!=='clearly_voiced'){h.elements['human-'+key].value=options[0];h.elements['human-'+key].fire('change');}
 h.elements['save-judgment'].click();assert.doesNotMatch(h.elements.comparison.textContent,/A =/);h.elements.reveal.click();assert.match(h.elements.comparison.textContent,/A =/);
});
test('reference oscillator is exact sine, 0.8 seconds, faded low gain, and invalid values rejected',async()=>{
 for(const frequency of [220,440]){
  const log=[];const context={currentTime:2,destination:{},resume:async()=>{},close(){},createOscillator(){return {frequency:{setValueAtTime:(...a)=>log.push(['frequency',...a])},set type(v){log.push(['type',v])},connect(){},start:t=>log.push(['start',t]),stop:t=>log.push(['stop',t])}},createGain(){return {gain:{setValueAtTime:(...a)=>log.push(['gain',...a]),linearRampToValueAtTime:(...a)=>log.push(['ramp',...a])},connect(){}}}};
  await lib.playReferenceTone(frequency,dataset.pitch_bounds,()=>context);
  assert.ok(log.some(x=>x[0]==='frequency'&&x[1]===frequency));assert.ok(log.some(x=>x[0]==='type'&&x[1]==='sine'));assert.ok(log.some(x=>x[0]==='stop'&&x[1]===2.8));
  assert.ok(log.some(x=>x[0]==='ramp'&&x[1]===.04));assert.ok(log.some(x=>x[0]==='ramp'&&x[1]===0));
 }
 for(const frequency of [null,NaN,0,-1,601,64])await assert.rejects(lib.playReferenceTone(frequency,dataset.pitch_bounds,()=>{throw Error('must not create oscillator')}),/유효한 F0/);
});
