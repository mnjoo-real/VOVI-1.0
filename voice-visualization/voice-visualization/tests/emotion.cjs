const {test}=require('node:test');
const assert=require('node:assert/strict');
const {emotionEmojiSpan,defaultEmotionIndicator,nextEmotionIndicator}=require('../frontend/emotion.js');
const {liveSpans}=require('../frontend/live-core.js');
const {renderAhn,renderOnlySTT}=require('../frontend/app.js');
const {renderEmotionEmoji,replayEmotionIndicator}=require('../frontend/emotion-replay.js');
const {EMOJI_CATALOG,EMOJI_STRUCTURE_VERSION}=require('../frontend/emoji-catalog.js');
const fs=require('node:fs');
const path=require('node:path');
const crypto=require('node:crypto');

test('trained seven-label SER uses the same provisional mapping and never substitutes disgust',()=>{
  const policy=JSON.parse(fs.readFileSync(path.join(__dirname,'../config/ser-emoji-mapping.json'),'utf8'));
  for(const [label,id] of Object.entries(policy.mapping)) {
    const span=emotionEmojiSpan({status:'accepted',label_space:policy.label_space,label});
    assert.equal(span?.emoji_id ?? null,id);
  }
  assert.equal(emotionEmojiSpan({status:'uncertain',label_space:policy.label_space,label:'neutral'}),null);
});

test('browser catalog matches the confirmed eight-role JSON and all local asset hashes',()=>{
  const root=path.resolve(__dirname,'..');
  const structure=JSON.parse(fs.readFileSync(path.join(root,'config/emoji-structure.json'),'utf8'));
  assert.equal(EMOJI_STRUCTURE_VERSION,structure.confirmed_date);
  assert.deepEqual(Object.keys(EMOJI_CATALOG),structure.items.map(x=>x.id));
  const manifest=JSON.parse(fs.readFileSync(path.join(root,'frontend/assets/twemoji-14.0.2/manifest.json'),'utf8'));
  for(const item of structure.items) {
    const span=emotionEmojiSpan({status:'accepted',label_space:'vovi-eight-roles',label:item.id});
    assert.equal(span.text,' '+item.glyph);
    assert.equal(span.aria_label,'추정 감정 표현: '+item.role);
    assert.equal(crypto.createHash('sha256').update(fs.readFileSync(path.join(root,'frontend',span.asset))).digest('hex'),manifest[path.basename(span.asset)].sha256);
  }
});

test('stored obsolete glyphs and arbitrary emoji IDs cannot override the final policy',()=>{
  assert.equal(emotionEmojiSpan({status:'accepted',label:'happy',emoji:'😊',emoji_id:'heart_eyes'}).emoji_id,'grinning_smiling_eyes');
  assert.equal(emotionEmojiSpan({status:'accepted',label_space:'vovi-eight-roles',label:'sleepy'}),null);
});
test('emotion overlay leaves Ahn styles and baseline transcript unchanged; one emoji per caption',()=>{
  const event={final:true,start:0,text:'안녕',words:[{start:0,end:1,text:'안녕',separator:'',emphasis:true,display_units:[{text:'안',color:'#83BF9A',extension:true},{text:'녕',font_weight:900}]}],emotion:{status:'accepted',label:'happy'}};
  const base=liveSpans(event,'ahn',0), enriched=liveSpans(event,'ahn_emoji',0);
  assert.deepEqual(enriched,base);
  assert.equal(enriched.filter(x=>x.kind==='emotion-emoji').length,0);
  assert.equal(nextEmotionIndicator(defaultEmotionIndicator(),event.emotion).emoji_id,'grinning_smiling_eyes');
  assert.equal(liveSpans(event,'stt',0)[0].text,'안녕');
  assert.deepEqual(liveSpans({...event,final:false},'ahn_emoji',0),[{text:'안녕',color:'#FFFFFF',font_weight:500}]);
});
test('unavailable and uncertain are distinct from accepted neutral',()=>{
  assert.equal(emotionEmojiSpan({status:'accepted',label:'neutral'}).text,' 😐');
  for(const label of ['other',undefined]) assert.equal(emotionEmojiSpan({status:'accepted',label}),null);
  for(const status of ['uncertain','unavailable']) assert.equal(emotionEmojiSpan({status,label:'happy'}),null);
});
test('replay emotion reads side-channel metadata and seeking/switching uses same clock',()=>{
  const timeline={segments:[{id:'s',start:0,end:2,text:'안녕',words:[{id:'w',start:.5,end:1,text:'안녕',visual:{color:'#FFFFFF',font_weight:500}}]}],metadata:{emotion:{segments:{s:{status:'accepted',label:'sad'}}}}};
  const original=JSON.stringify(timeline);
  assert.deepEqual(renderEmotionEmoji(.4,timeline),[]);
  assert.deepEqual(renderEmotionEmoji(.5,timeline),renderAhn(.5,timeline));
  assert.equal(replayEmotionIndicator(.5,timeline).emoji_id,'crying');
  assert.equal(replayEmotionIndicator(-.1,timeline).emoji_id,'neutral');
  assert.equal(renderOnlySTT(.5,timeline)[0].text,'안녕');
  assert.deepEqual(renderEmotionEmoji(2,timeline),[]);
  assert.equal(JSON.stringify(timeline),original);
});
test('indicator defaults to neutral, holds through uncertainty, and returns on accepted neutral',()=>{
  const initial=defaultEmotionIndicator();
  assert.equal(initial.emoji_id,'neutral');
  assert.equal(initial.display_source,'default');
  const happy=nextEmotionIndicator(initial,{status:'accepted',label:'happy'});
  assert.equal(happy.emoji_id,'grinning_smiling_eyes');
  for(const emotion of [undefined,{status:'uncertain',label:'sad'},{status:'unavailable'}])
    assert.deepEqual(nextEmotionIndicator(happy,emotion),happy);
  assert.equal(nextEmotionIndicator(happy,{status:'accepted',label:'neutral'}).emoji_id,'neutral');
});
