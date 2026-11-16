const test=require('node:test'),assert=require('node:assert/strict'),fs=require('node:fs');
const {alignment65PlaybackInterval,alignment65StorageKey,alignment65Export}=require('../frontend/alignment_validation.js');
const review=JSON.parse(fs.readFileSync('data/validation/milestone_6_5r_review_set.json','utf8'));

test('corrected clip playback converts absolute source time exactly once',()=>{
  const s=review.samples[0],p=alignment65PlaybackInterval(s,'word');
  assert.equal(p.absoluteStart,440.76);assert.equal(p.start,440.76-s.audio.source_start_abs);
  assert.equal(p.end,441.36-s.audio.source_start_abs);
  const broken=structuredClone(s);broken.word_local_start-=broken.audio.source_start_abs;
  assert.throws(()=>alignment65PlaybackInterval(broken,'word'));
});
test('all corrected contexts contain the same canonical target',()=>{
  for(const s of review.samples){const context=alignment65PlaybackInterval(s,'context'),word=alignment65PlaybackInterval(s,'word');assert.ok(context.start<=word.start&&word.end<=context.end);}
});
test('rejected candidate and accepted interval retain their own coordinates',()=>{
  for(const s of review.samples)for(const u of s.units){for(const kind of ['candidate','accepted']){
    const p=alignment65PlaybackInterval(s,kind,u);
    if(u[kind+'_start']===null)assert.equal(p,null);else {assert.equal(p.absoluteStart,u[kind+'_start']);assert.equal(p.start,u[kind+'_start']-s.audio.source_start_abs);}
  }}
});
test('new review cannot reuse old storage or exports and starts blank',()=>{
  const old={version:'milestone_6_5',dataset_id:review.dataset_id};assert.notEqual(alignment65StorageKey(review),alignment65StorageKey(old));
  const empty=alignment65Export(review,{});assert.equal(empty.version,'milestone_6_5r');assert.equal(empty.completed,0);assert.deepEqual(empty.events,[]);
});
