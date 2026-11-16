const {test}=require('node:test');
const assert=require('node:assert/strict');
const {temporalWindowAt,validateTemporalRows}=require('../frontend/va-replay.js');
const {renderAhn}=require('../frontend/app.js');
const fs=require('node:fs');
const path=require('node:path');

test('VA replay never reveals a future window; backwards seeks reconstruct state',()=>{
 const rows=[{start_seconds:0,end_seconds:3,status:'ok',valence:.4,arousal:.5},
             {start_seconds:1,end_seconds:4,status:'exact_silence',valence:null,arousal:null}];
 validateTemporalRows(rows);
 assert.equal(temporalWindowAt(2.9,rows),null);
 assert.equal(temporalWindowAt(3,rows),rows[0]);
 assert.equal(temporalWindowAt(4,rows),rows[1]);
 assert.equal(temporalWindowAt(3.5,rows),rows[0]);
 assert.equal(temporalWindowAt(10,rows),null);
});
test('invalid timing, nonfinite values and unknown status are rejected',()=>{
 const valid={start_seconds:0,end_seconds:3,status:'ok',valence:.4,arousal:.5};
 for(const rows of [[],[valid,valid],[{...valid,valence:NaN}],[{...valid,status:'neutral'}],[{...valid,start_seconds:-1}]])
  assert.throws(()=>validateTemporalRows(rows));
});
const root=path.resolve(__dirname,'..');
const localArtifactsAvailable=fs.existsSync(path.join(root,'data/processed/speech_full_timeline.json'))&&
 fs.existsSync(path.join(root,'fine tuning/results/speech-full-va/raw_va_windows.jsonl'));
test('actual speech_full timeline and VA exports cover the same original audio without changing captions',
 {skip:!localArtifactsAvailable},()=>{
 const timeline=JSON.parse(fs.readFileSync(path.join(root,'data/processed/speech_full_timeline.json'),'utf8'));
 const rows=fs.readFileSync(path.join(root,'fine tuning/results/speech-full-va/raw_va_windows.jsonl'),'utf8').trim().split(/\r?\n/).map(JSON.parse);
 validateTemporalRows(rows);
 assert.ok(Math.abs(rows.at(-1).end_seconds-timeline.audio.duration)<.001);
 const before=JSON.stringify(timeline);
 const segment=timeline.segments.find(s=>s.words?.length);
 assert.ok(renderAhn(segment.words[0].start+.01,timeline).length>0);
 assert.equal(JSON.stringify(timeline),before);
 assert.equal(timeline.metadata.emotion,undefined);
});
