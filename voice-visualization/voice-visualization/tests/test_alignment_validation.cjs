const test=require('node:test'),assert=require('node:assert/strict');
const {alignment65StorageKey,alignment65Export,alignment65Complete}=require('../frontend/alignment_validation.js');
test('6.5 autosave namespace excludes old alignment and F0 review',()=>{
  const key=alignment65StorageKey({dataset_id:'test'});assert.equal(key,'vovi-alignment-6-5-test');assert.notEqual(key,'vovi-alignment-6-test');assert.ok(!key.startsWith('vovi-human-5-7r-'));
});
test('6.5 export contains stable enums, notes and drafts without inventing submissions',()=>{
  const review={dataset_id:'test',samples:[{word_id:'w'}]};
  const empty=alignment65Export(review,{});assert.equal(empty.version,'milestone_6_5');assert.equal(empty.completed,0);
  const data=alignment65Export(review,{w:{judgments:{accepted_quality:'cannot_judge'},unit_judgments:{},note:'연음',submitted:false}});
  assert.equal(data.completed,0);assert.equal(data.events[0].judgments.accepted_quality,'cannot_judge');assert.equal(data.events[0].note,'연음');assert.equal(data.production_promotion,false);
});
test('submission requires every applicable word and candidate judgment',()=>{
  const sample={question_keys:['accepted_quality'],recovery_unit_ids:['u']};
  assert.equal(alignment65Complete(sample,{judgments:{accepted_quality:'mostly_good'}}),false);
  assert.equal(alignment65Complete(sample,{judgments:{accepted_quality:'mostly_good'},unit_judgments:{u:'cannot_judge'}}),true);
});
test('per-interval survey isolates progress and requires each playable interval',()=>{
  const {ALIGNMENT65_SURVEY,alignment65Intervals}=require('../frontend/alignment_validation.js');
  const sample={word_id:'w',units:[{unit_id:'a',candidate_start:1,candidate_end:1.02},{unit_id:'b',candidate_start:1.02,candidate_end:1.2},{unit_id:'missing',candidate_start:null,candidate_end:null}]};
  const review={version:'milestone_6_5r',dataset_id:'test',survey_version:ALIGNMENT65_SURVEY,samples:[sample]};
  assert.notEqual(alignment65StorageKey(review),alignment65StorageKey({...review,survey_version:undefined}));
  assert.equal(alignment65Intervals(sample).length,2);
  const event={survey_version:ALIGNMENT65_SURVEY,interval_judgments:{a:{heard:'향후',severity:'clear'}}};
  assert.equal(alignment65Complete(sample,event),false);
  event.interval_judgments.b={heard:'',severity:'cannot_judge'};assert.equal(alignment65Complete(sample,event),true);
  event.interval_judgments.a.heard=' ';assert.equal(alignment65Complete(sample,event),false);
  event.interval_judgments.a.heard='향후';event.submitted=true;
  const exported=alignment65Export(review,{w:event});assert.equal(exported.survey_version,ALIGNMENT65_SURVEY);assert.equal(exported.completed,1);assert.equal(exported.events[0].interval_judgments.a.heard,'향후');
});
