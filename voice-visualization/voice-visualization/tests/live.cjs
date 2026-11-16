const {test} = require('node:test');
const assert = require('node:assert/strict');
const {PCMResampler, liveSpans} = require('../frontend/live-core.js');

test('44100 and 48000 resampling keeps exact sample clock across irregular messages', () => {
  for (const rate of [44100,48000,16000]) {
    const pcm = Float32Array.from({length:rate*2}, (_, i) => Math.sin(i/70)*.3);
    const one = new PCMResampler(rate).push(pcm);
    const resampler = new PCMResampler(rate); const pieces = [];
    for (let i=0; i<pcm.length; i+=137) pieces.push(...resampler.push(pcm.subarray(i,i+137)));
    assert.equal(pieces.length,32000); assert.deepEqual(Float32Array.from(pieces),one);
  }
});
test('long captions advance to a new page without losing later words or changing their clock', () => {
  const words = Array.from({length:30}, (_,i)=>({text:'가나다라',start:i*.2,end:(i+1)*.2,separator:i?' ':''}));
  const event = {final:true,start:0,text:words.map(w=>w.text).join(' '),words};
  const early = liveSpans(event,'ahn',0).map(x=>x.text).join('');
  const late = liveSpans(event,'ahn',5.8).map(x=>x.text).join('');
  assert.equal(early,'가나다라');
  assert(late.length<=50);
  assert.equal(liveSpans(event,'stt',5.8)[0].text, late);
});
test('word paint-on with syllable colors, interior tilde, one terminal emphasis, pause before space', () => {
  const event = {final:true,text:'가나 다',start:1,words:[
    {start:1,end:1.6,text:'가나',separator:'',emphasis:true,display_units:[
      {text:'가',color:'#83BF9A',extension:true},{text:'나',color:'#D35634'}]},
    {start:2,end:2.3,text:'다',separator:' ',pause:true,display_units:[{text:'다'}]}]};
  assert.equal(liveSpans(event,'ahn',0).map(x=>x.text).join(''),'가~나!');
  assert.equal(liveSpans(event,'ahn',1).map(x=>x.text).join(''),'가~나!… 다');
  assert.equal(liveSpans(event,'stt',0).map(x=>x.text).join(''),'가나 다');
  assert.equal(liveSpans({...event,final:false},'ahn',0).map(x=>x.text).join(''),'가나 다');
});
