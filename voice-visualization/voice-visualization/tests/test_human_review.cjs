const {test}=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const vm=require('node:vm');
const {humanAnnotation,humanExport,completeHumanJudgments}=require('../frontend/human_review.js');
const dataset=JSON.parse(fs.readFileSync('data/validation/milestone_5_7_review_set.json','utf8'));

test('human annotation validates all category questions, preserves notes, exports drafts separately',()=>{
 const event=dataset.events.find(e=>e.categories.includes('continuous_only_f0'));
 const answers=Object.fromEntries(event.categories.flatMap(c=>Object.entries(dataset.questions[c]).map(([k,v])=>[k,v[0]])));
 assert.equal(completeHumanJudgments(event,answers,dataset),true);
 const a=humanAnnotation(event,answers,'note',dataset,'blind',false);
 const exported=humanExport({[a.event_id]:a},dataset);
 assert.equal(exported.review_version,'5.7');assert.equal(exported.reviewer,null);assert.equal(exported.completed,1);
 assert.equal(exported.events[0].note,'note');assert.deepEqual(exported.events[0].estimate_order,event.estimate_order);
 assert.throws(()=>humanAnnotation(event,{bad:'yes'},'',dataset,'blind',false),/Invalid/);
 assert.throws(()=>humanAnnotation(event,{},'',dataset,'blind',false),/every/);
 const draft=humanAnnotation(event,{},'',dataset,'blind',false,false);
 assert.equal(humanExport({[draft.event_id]:draft},dataset).completed,0);
});

function harness(cache={}) {
 const elements={};let downloaded;
 function element(tag='DIV') {
  const e={tagName:tag.toUpperCase(),children:[],handlers:{},value:'',hidden:false,disabled:false,paused:true,currentTime:0,textContent:'',
   append(...values){this.children.push(...values)},replaceChildren(...values){this.children=[...values];this.textContent=''},
   addEventListener(name,fn){(this.handlers[name]??=[]).push(fn)},fire(name){for(const fn of this.handlers[name]??[])fn()},
   pause(){this.paused=true},play(){this.paused=false;return Promise.resolve()},click(){this.fire('click')}};
  Object.defineProperty(e,'id',{set(value){elements[value]=e},get(){return Object.keys(elements).find(k=>elements[k]===e)}});
  Object.defineProperty(e,'options',{get(){return this.children.filter(c=>c.tagName==='OPTION')}});return e;
 }
 for(const id of ['validation-status','event-audio','human-controls','human-judgment','legacy-judgment','judgment','preview-panel','category','note','save-judgment','annotation-status','human-position','progress','export','review-mode','metrics','comparison','reveal','event','review','event-title','event-context','target-context','clip-context','human-questions','previous','next'])elements[id]=element();
 elements['review-mode'].value='blind';
 const label=element();
 const context={document:{getElementById:id=>elements[id],createElement:element,querySelector:()=>label,addEventListener(){}},
  location:{href:'http://localhost/frontend/validation.html?review=milestone_5_7'},fetch:async()=>({ok:true,json:async()=>dataset}),
  localStorage:{getItem:key=>cache[key]||null,setItem:(key,value)=>cache[key]=value},URL:class extends URL{static createObjectURL(){return 'blob:test'}static revokeObjectURL(){}},
  Blob:class{constructor(parts){downloaded=JSON.parse(parts.join(''))}},Date,module:{exports:{}}};
 vm.createContext(context);vm.runInContext(fs.readFileSync('frontend/human_review.js','utf8'),context);
 return {elements,context,cache,download:()=>downloaded};
}

test('5.7 query loads blind workflow, submissions reveal, navigation/export/progress persist',async()=>{
 const h=harness();vm.runInContext(fs.readFileSync('frontend/validation.js','utf8'),h.context);await new Promise(r=>setImmediate(r));
 const e=h.elements;assert.match(e['validation-status'].textContent,/56 unique/);
 assert.match(e.metrics.textContent,/hidden/);assert.equal(e.reveal.disabled,true);assert.equal(e['preview-panel'].hidden,true);
 assert.equal(e['event-audio'].src.includes('/data/validation/audio/'),true);
 e['save-judgment'].click();assert.match(e['annotation-status'].textContent,/every/);
 const first=dataset.events[0];for(const c of first.categories)for(const [key,options]of Object.entries(dataset.questions[c])){e['human-'+key].value=options[0];e['human-'+key].fire('change')}
 e.note.value='saved note';e.note.fire('input');assert.match(e.progress.textContent,/Completed 0/);
 e['save-judgment'].click();assert.match(e.progress.textContent,/Completed 1/);assert.equal(e.reveal.disabled,false);
 assert.match(e.metrics.textContent,/hidden/);e.reveal.click();assert.match(e.metrics.textContent,/legacy_f0_hz/);
 e.next.click();assert.match(e['human-position'].textContent,/Event 2/);assert.match(e.metrics.textContent,/hidden/);
 e.previous.click();assert.equal(e.note.value,'saved note');assert.match(e.metrics.textContent,/hidden/);
 e.export.click();assert.equal(h.download().completed,1);assert.equal(h.download().events[0].note,'saved note');
 const restored=harness(h.cache);await restored.context.initializeHumanReview();assert.match(restored.elements.progress.textContent,/Completed 1/);
 assert.equal(restored.elements.note.value,'saved note');
 restored.elements.reveal.click();restored.elements.note.value='revised after reveal';restored.elements.note.fire('input');
 restored.elements['save-judgment'].click();restored.elements.export.click();
 assert.equal(restored.download().events[0].automatic_values_seen_before_submission,true);
});

test('diagnostic mode exposes answers deliberately and records exposure',async()=>{
 const h=harness();await h.context.initializeHumanReview();const e=h.elements;
 e['review-mode'].value='diagnostic';e['review-mode'].fire('change');assert.match(e.metrics.textContent,/thresholds/);
 const event=dataset.events[0];for(const c of event.categories)for(const [key,options]of Object.entries(dataset.questions[c]))e['human-'+key].value=options[0];
 e['save-judgment'].click();e.export.click();assert.equal(h.download().events[0].automatic_values_seen_before_submission,true);
});
