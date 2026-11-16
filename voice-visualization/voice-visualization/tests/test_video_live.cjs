const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const {availableVideoSamples} = require('../frontend/video-live.js');

async function main() {
  assert.equal(availableVideoSamples(.499, 32000), 7984);
  assert.equal(availableVideoSamples(100, 32000), 32000);
  assert.equal(availableVideoSamples(-1, 32000), 0);
  const elements = new Map(), timers = [], calls = [], requests = [];
  function element() {
    return {disabled:false, hidden:false, currentTime:0, paused:true, value:'0', dataset:{}, style:{},
      append(){}, replaceChildren(){}, addEventListener(){}, load(){},
      async play(){this.paused=false;}, pause(){this.paused=true;}};
  }
  const document = {getElementById(id){if(!elements.has(id))elements.set(id,element());return elements.get(id);},
    createElement:element};
  const context = vm.createContext({document, window:{addEventListener(){}}, console, Float32Array,
    setTimeout,clearTimeout,AbortController,performance:{now:()=>0},
    setInterval(fn){timers.push(fn);return timers.length;}, clearInterval(){},
    defaultEmotionIndicator:()=>({}),nextEmotionIndicator:()=>({}),paintEmotionIndicator(){},liveSpans:()=>[],
    async fetch(url, options) {
      calls.push(url);
      if(url.endsWith('/page-access'))return {ok:true,json:async()=>({access_token:'test-page-token'})};
      if(url.endsWith('manifest.json'))return {ok:true,json:async()=>({language:'en',videos:[{name:'test',video:'video.mp4',pcm:'audio.f32'}]})};
      if(url==='audio.f32')return {ok:true,arrayBuffer:async()=>new Float32Array(32000).buffer};
      requests.push({url,options,played:document.getElementById('video').currentTime});
      if(url.endsWith('/start'))return {ok:true,json:async()=>({session:'token',sample_rate:16000,chunk_seconds:.5,emotion_available:true})};
      return {ok:true,json:async()=>({events:[],next_sequence:Number(options.headers['X-Live-Sequence'])+1})};
    }});
  vm.runInContext(fs.readFileSync(require.resolve('../frontend/video-live.js'),'utf8'),context);
  const settle=()=>new Promise(resolve=>setImmediate(resolve));
  await settle();
  await document.getElementById('start').onclick();
  const video=document.getElementById('video');
  video.currentTime=.49;timers[0]();await settle();
  assert.equal(requests.filter(r=>r.url.endsWith('/chunk')).length,0,'do not send future audio');
  video.currentTime=.5;timers[0]();await settle();
  const first=requests.find(r=>r.url.endsWith('/chunk'));
  assert.equal(first.options.body.length,8000);
  assert.equal(first.options.headers['X-Live-Sequence'],'0');
  assert.equal(first.options.headers['X-Live-Page-Access'],'test-page-token');
  assert.ok(first.options.body.length<=first.played*16000);
  video.currentTime=.75;document.getElementById('stop').onclick();
  timers[0]();await settle();
  const chunks=requests.filter(r=>r.url.endsWith('/chunk'));
  assert.equal(chunks[1].options.body.length,4000,'flush only the played partial chunk');
  assert.equal(chunks[1].options.headers['X-Live-Sequence'],'1');
  timers[0]();await settle();
  assert.equal(requests.at(-1).url,'/api/live/finish');
  assert.equal(requests.at(-1).options.headers['X-Live-Sequence'],'2');
  assert.equal(document.getElementById('start').disabled,false);
  assert.equal(video.paused,true);
  console.log('Video live tests passed: causal chunk pacing, sequence order, partial tail and finish.');
}
main().catch(error=>{console.error(error);process.exitCode=1;});
