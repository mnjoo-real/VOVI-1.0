const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const {renderOnlySTT,renderAhn}=require('../frontend/app.js');
const timeline=JSON.parse(fs.readFileSync(require('node:path').join(__dirname,'../data/samples/sample_timeline.json'),'utf8'));
const text=spans=>spans.map(s=>s.text).join('');
test('STT pops on with plain full transcript',()=>{
 assert.equal(text(renderOnlySTT(.8,timeline)),timeline.segments[0].text);
 assert.deepEqual(renderOnlySTT(.8,timeline)[0],{text:timeline.segments[0].text,color:'#FFFFFF',font_weight:500});
});
test('paint-on exact start, forward seek, backward seek, restart',()=>{
 const words=timeline.segments[0].words;
 assert.equal(text(renderAhn(.8,timeline)),words[0].text);
 const later=renderAhn(5,timeline);
 assert.equal(text(later).replace(/[~!]/g,''),timeline.segments[0].text);
 assert.equal(text(renderAhn(.8,timeline)),words[0].text);
 assert.deepEqual(renderAhn(0,timeline),[]);
 assert.ok(text(renderAhn(words[1].start,timeline)).includes(words[1].text));
});
test('punctuation, colors and weights',()=>{
 const spans=renderAhn(5,timeline);
 assert.ok(text(spans).includes('~'));
 assert.ok(text(spans).includes('!'));
 assert.ok(text(renderAhn(16,timeline)).includes('\u2026'));
 assert.equal(new Set(spans.filter(s=>s.color).map(s=>s.color)).size,5);
 assert.equal(new Set(spans.filter(s=>s.font_weight).map(s=>s.font_weight)).size,4);
});
test('condition switching at same timestamp and gaps',()=>{
 const before=JSON.stringify(timeline);
 const ahn=renderAhn(2,timeline);
 assert.equal(text(renderOnlySTT(2,timeline)),timeline.segments[0].text);
 assert.deepEqual(renderAhn(2,timeline),ahn);
 assert.equal(JSON.stringify(timeline),before);
 for(const time of [0,5.6,5.9,18]){
  assert.deepEqual(renderAhn(time,timeline),[]);
  assert.deepEqual(renderOnlySTT(time,timeline),[]);
 }
});
test('unit visuals fall back and emphasis collapses once per word',()=>{
 const fixture=structuredClone(timeline);
 const word=fixture.segments[0].words[0];
 word.units=[{text:word.text.slice(0,1),visual:{color:'#D35634'},style:{emphasis:true}},{text:word.text.slice(1),style:{emphasis:true}}];
 const spans=renderAhn(.8,fixture);
 assert.equal(text(spans),word.text+'!');
 assert.equal(spans[0].color,'#D35634');
 assert.equal(spans[1].color,word.visual.color);
});

test('page wiring loads media and rerenders on condition, seek, pause and restart',async()=>{
 const vm=require('node:vm');
 const elements={};
 function element(){return {hidden:true,disabled:true,value:'stt',currentTime:0,paused:true,ended:false,style:{},children:[],events:{},append(child){this.children.push(child)},replaceChildren(child){this.children=[child]},addEventListener(name,fn){(this.events[name]??=[]).push(fn)},fire(name){for(const fn of this.events[name]??[]) fn()}}}
 for(const id of ['audio','caption','condition','status','restart','debug']) elements[id]=element();
 let frameCallback;
 const context={document:{getElementById:id=>elements[id],createElement:element},location:{href:'http://localhost:8000/frontend/'},URL,fetch:async()=>({ok:true,json:async()=>timeline}),requestAnimationFrame:fn=>{frameCallback=fn;return 1},cancelAnimationFrame:()=>{frameCallback=null}};
 vm.runInNewContext(fs.readFileSync(require('node:path').join(__dirname,'../frontend/app.js'),'utf8'),context);
 await new Promise(resolve=>setImmediate(resolve));
 const {audio,caption,condition,restart}=elements;
 const visible=()=>caption.children[0].children.map(s=>s.textContent).join('');
 assert.equal(audio.src,'http://localhost:8000/data/audio/sample.wav');
 audio.currentTime=.8;audio.fire('seeked');
 assert.equal(visible(),timeline.segments[0].text);
 audio.paused=false;audio.fire('play');
 condition.value='ahn';condition.fire('change');
 assert.equal(audio.currentTime,.8);assert.equal(audio.paused,false);
 assert.equal(visible(),timeline.segments[0].words[0].text);
 audio.currentTime=5;frameCallback();
 assert.ok(visible().includes('!'));
 audio.currentTime=.8;audio.fire('seeking');
 assert.equal(visible(),timeline.segments[0].words[0].text);
 audio.paused=true;audio.fire('pause');assert.equal(frameCallback,null);
 audio.paused=false;audio.fire('play');assert.equal(typeof frameCallback,'function');
 restart.fire('click');assert.equal(audio.currentTime,0);assert.equal(caption.hidden,true);
});
