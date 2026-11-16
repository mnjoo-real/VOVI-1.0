const {test}=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const vm=require('node:vm');
const {renderAhn,renderOnlySTT}=require('../frontend/app.js');

function fixture() {
 return {version:'0.1',audio:{src:'../audio/speech_debug.wav',duration:4},metadata:{visual_mapping_enabled:true,
  visual_mapping:{punctuation:{suffix_order:['extension','emphasis']}}},segments:[{id:'s',start:1,end:3.8,text:'정말! 중요한',words:[
   {id:'a',text:'정말!',start:1,end:1.5,separator:'',visual:{color:'#83BF9A',font_weight:300,extension_marker:null,emphasis_marker:null,pause_before_marker:null},style:{emphasis:false}},
   {id:'b',text:'중요한',start:2,end:3,separator:' ',visual:{color:'#D35634',font_weight:900,extension_marker:'~',emphasis_marker:'!',pause_before_marker:'…'},style:{extension:true,emphasis:true,pause_before:true},acoustic:{rms:.9,f0_hz:300},duration:1,pause_before:.5},
  ]}]};
}
const text=spans=>spans.map(s=>s.text).join('');

test('mapped Only STT stays white fixed-weight pop-on without markers',()=>{
 const t=fixture(); const before=JSON.stringify(t);
 for(const time of [1,1.5,2,3]) assert.deepEqual(renderOnlySTT(time,t),[{text:t.segments[0].text,color:'#FFFFFF',font_weight:500}]);
 assert.equal(JSON.stringify(t),before);
});

test('mapped Ahn paint-on composes color weight separate markers and deterministic seeking',()=>{
 const t=fixture();const before=JSON.stringify(t);
 assert.equal(text(renderAhn(1,t)),'정말!');
 const later=renderAhn(2,t);
 assert.equal(text(later),'정말! … 중요한~!');
 assert.deepEqual(later.filter(s=>s.word_id==='b').map(s=>s.kind),['pause-marker','word-text','extension-marker','emphasis-marker']);
 assert.ok(later.filter(s=>s.word_id==='b').every(s=>s.color==='#D35634'&&s.font_weight===900));
 assert.equal(text(renderAhn(1.5,t)),'정말!');
 assert.deepEqual(renderAhn(2,t),later);
 assert.deepEqual(renderAhn(0,t),[]);
 assert.equal(JSON.stringify(t),before);
});

test('automatic renderer consumes mapped markers without independently interpreting labels',()=>{
 const t=fixture(); const w=t.segments[0].words[1];
 w.style={extension:false,emphasis:false,pause_before:false};
 assert.equal(text(renderAhn(2,t)),'정말! … 중요한~!');
 w.visual.extension_marker=null;w.visual.emphasis_marker=null;w.visual.pause_before_marker=null;
 w.style={extension:true,emphasis:true,pause_before:true};
 assert.equal(text(renderAhn(2,t)),'정말! 중요한');
});

test('future units have independent colors/weights and collapse emphasis once per word',()=>{
 const t=fixture(); const w=t.segments[0].words[1];
 w.visual.extension_marker=null;
 w.units=[{text:'중',visual:{color:'#83BF9A',font_weight:300,emphasis_marker:'!'}},
          {text:'요한',visual:{color:'#D35634',font_weight:900,emphasis_marker:'!'}}];
 const spans=renderAhn(2,t);
 assert.equal(text(spans),'정말! … 중요한!');
 assert.equal(spans.filter(s=>s.kind==='emphasis-marker').length,1);
 assert.deepEqual(spans.filter(s=>s.word_id==='b'&&s.kind==='word-text').map(s=>[s.color,s.font_weight]),[['#83BF9A',300],['#D35634',900]]);
});

test('mapped page playback events switching debug inspection and DOM marker separation',async()=>{
 function element(){return {hidden:true,disabled:true,value:'stt',currentTime:0,paused:true,ended:false,style:{},children:[],events:{},append(c){this.children.push(c)},replaceChildren(c){this.children=[c]},addEventListener(n,f){(this.events[n]??=[]).push(f)},fire(n){for(const f of this.events[n]??[])f()}}}
 const elements=Object.fromEntries(['audio','caption','condition','status','restart','debug','debug-panel'].map(id=>[id,element()]));
 let frame;
 const t=fixture();const context={document:{getElementById:id=>elements[id],createElement:element},location:{href:'http://localhost/frontend/?timeline=../data/processed/speech_debug_timeline.json&debug=1'},URL,fetch:async()=>({ok:true,json:async()=>t}),requestAnimationFrame:f=>{frame=f;return 1},cancelAnimationFrame:()=>{frame=null}};
 vm.runInNewContext(fs.readFileSync(path.join(__dirname,'../frontend/app.js'),'utf8'),context);
 await new Promise(resolve=>setImmediate(resolve));
 const {audio,caption,condition,restart,debug}=elements;
 const visible=()=>caption.children[0].children.map(s=>s.textContent).join('');
 audio.currentTime=2;audio.fire('seeked');assert.equal(visible(),t.segments[0].text);
 audio.paused=false;audio.fire('play'); const src=audio.src;
 condition.value='ahn';condition.fire('change');
 assert.equal(audio.currentTime,2);assert.equal(audio.paused,false);assert.equal(audio.src,src);
 assert.equal(visible(),'정말! … 중요한~!');
 assert.ok(caption.children[0].children.some(s=>s.className==='emphasis-marker'));
 const inspection=JSON.parse(debug.textContent);assert.equal(inspection.word,'중요한');assert.equal(inspection.visual.color,'#D35634');assert.equal(inspection.acoustic.f0_hz,300);
 assert.equal(elements['debug-panel'].hidden,false);
 audio.currentTime=1;audio.fire('seeking');assert.equal(visible(),'정말!');
 audio.paused=true;audio.fire('pause');assert.equal(frame,null);
 audio.paused=false;audio.fire('play');assert.equal(typeof frame,'function');
 restart.fire('click');assert.equal(audio.currentTime,0);assert.equal(caption.hidden,true);
});

test('developer inspection is completely hidden without debug=1',async()=>{
 const elements={};for(const id of ['audio','caption','condition','status','restart','debug','debug-panel']) elements[id]={style:{},append(){},replaceChildren(){},addEventListener(){},value:'ahn',currentTime:2,paused:true};
 const context={document:{getElementById:id=>elements[id],createElement:()=>({style:{},append(){}})},location:{href:'http://localhost/frontend/'},URL,fetch:async()=>({ok:true,json:async()=>fixture()})};
 vm.runInNewContext(fs.readFileSync(path.join(__dirname,'../frontend/app.js'),'utf8'),context);
 await new Promise(resolve=>setImmediate(resolve));
 assert.equal(elements['debug-panel'].hidden,true);
 assert.equal(elements.debug.textContent,undefined);
});
