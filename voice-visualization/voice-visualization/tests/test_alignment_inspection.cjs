const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const {exportAlignmentJudgments} = require('../frontend/alignment.js');
test('alignment export does not invent missing human judgments', () => {
  const review={dataset_id:'test',samples:[{word_id:'a'},{word_id:'b'}]};
  assert.equal(exportAlignmentJudgments(review,{}).manual_validation_completed,false);
  assert.equal(exportAlignmentJudgments(review,{a:{judgment:'대체로 맞음'}}).manual_validation_completed,false);
  assert.equal(exportAlignmentJudgments(review,{a:{judgment:'대체로 맞음'},b:{judgment:'판단하기 어려움'}}).manual_validation_completed,true);
});
test('Milestone 6 data units do not alter production renderers', () => {
  const source=fs.readFileSync('frontend/app.js','utf8'); const context={module:{exports:{}},console};vm.createContext(context);vm.runInContext(source,context);
  const timeline=JSON.parse(fs.readFileSync('data/processed/speech_full_timeline.json','utf8'));
  const changed=structuredClone(timeline);
  for(const segment of changed.segments) for(const word of segment.words) word.units=[{text:'가',unit_type:'hangul_syllable',start:word.start,end:word.end}];
  for(const segment of timeline.segments) {
    const time=segment.end-.001;
    const expected=JSON.stringify(context.module.exports.renderAhn(time,timeline));
    const expectedSTT=JSON.stringify(context.module.exports.renderOnlySTT(time,timeline));
    assert.equal(JSON.stringify(context.module.exports.renderAhn(time,changed)),expected);
    assert.equal(JSON.stringify(context.module.exports.renderOnlySTT(time,changed)),expectedSTT);
  }
});
