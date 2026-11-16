const assert=require('node:assert/strict');
const {replayStateAt}=require('../frontend/video-replay.js');
const {rawVAAt}=require('../frontend/video-replay.js');
const {liveSpans}=require('../frontend/live-core.js');
const emotionAPI={defaultEmotionIndicator:()=>({id:'default-neutral'}),
  nextEmotionIndicator:(previous,emotion)=>emotion?.status==='accepted'?{id:emotion.label}:previous};
const events=[
  {id:'a',final:true,start:0,end:5,text:'first next',emotion:{status:'accepted',label:'happy'},
   words:[{text:'first',start:1,end:2,display_units:[{text:'first',color:'#83BF9A',font_weight:700}]},
          {text:'next',start:3,end:4}]},
  {id:'b',final:true,start:5,end:8,text:'uncertain',emotion:{status:'uncertain',label:'sad'},
   words:[{text:'uncertain',start:6,end:7}]},
  {id:'c',final:true,start:8,end:10,text:'last',emotion:{status:'accepted',label:'angry'},
   words:[{text:'last',start:8,end:9}]}
];
assert.equal(replayStateAt(.5,events,emotionAPI).active,null);
assert.equal(replayStateAt(.5,events,emotionAPI).indicator.id,'default-neutral');
let state=replayStateAt(1.5,events,emotionAPI);
let spans=liveSpans(state.active,'ahn',state.elapsed);
assert.equal(spans.map(s=>s.text).join(''),'first');
assert.equal(spans[0].color,'#83BF9A');assert.equal(spans[0].font_weight,700);
state=replayStateAt(3.5,events,emotionAPI);
assert.equal(liveSpans(state.active,'ahn',state.elapsed).map(s=>s.text).join(''),'first next');
assert.equal(replayStateAt(5,events,emotionAPI).active,null,'clear stale captions between utterances');
assert.equal(replayStateAt(6.5,events,emotionAPI).indicator.id,'happy','uncertain result holds earlier accepted emoji');
assert.equal(replayStateAt(8.5,events,emotionAPI).indicator.id,'angry');
assert.equal(replayStateAt(1.5,events,emotionAPI).indicator.id,'happy','backward seek reconstructs history');
assert.equal(replayStateAt(0,events,emotionAPI).indicator.id,'default-neutral','restart restores UI default');
assert.deepEqual(replayStateAt(3.5,events,emotionAPI),replayStateAt(3.5,events,emotionAPI),'pause and speed do not change media-time state');
console.log('Replay clock tests passed: word reveal, styles, gaps, uncertainty, backward seek and restart.');
const va=[{start_seconds:1,end_seconds:3,status:'ok',valence:.2,arousal:.7},
          {start_seconds:5,end_seconds:6,status:'unavailable',valence:null,arousal:null}];
assert.equal(rawVAAt(0,va),null);
assert.equal(rawVAAt(2,va).valence,.2);
assert.equal(rawVAAt(3,va),null,'clear VA at interval end rather than hold stale values');
assert.equal(rawVAAt(5.5,va).valence,null,'missing value is not a neutral or zero estimate');
assert.equal(rawVAAt(2,va).arousal,.7,'rewind restores the old VA');
console.log('VA replay timing tests passed.');
