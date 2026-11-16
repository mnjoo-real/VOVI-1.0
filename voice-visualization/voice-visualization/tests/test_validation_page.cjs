const {test}=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const vm=require('node:vm');
const {JUDGMENTS,buildAnnotation,annotationExport}=require('../frontend/validation.js');
const {comparisonRows}=require('../frontend/validation.js');

function eventFixture(){return {event_id:'emphasis_a',canonical_word_id:'a',category:'emphasis',subgroup:'positive',judgment_type:'emphasis',word:'정말!',start:1,end:1.5,duration:.5,gap_before:.2,detector_output:{emphasis:true,extension:false,pause_before:false},acoustic:{rms:.1,f0_hz:300,voiced_fraction:.1},visual:{color:'#D35634',font_weight:700,emphasis_marker:'!'},thresholds:{emphasis_pitch_hz:280},clip:{audio_path:'audio/emphasis/a.wav',source_start:0,source_end:3,duration:3,event_offset_seconds:1},sampling_reason:'all emphasis'}}
const dataset={dataset_id:'dataset',source_timeline:'speech_full_timeline.json',source_timeline_sha256:'sha',source_audio:'speech_full.wav'};

test('F0 and global pause comparisons display both methods and survive annotation export',()=>{
 const event={...eventFixture(),category:'f0_comparison',judgment_type:'f0',
  f0_comparison:{legacy:{f0_hz:null,voiced_fraction:0,frame_count:1,voiced_frame_count:0},continuous:{f0_hz:220,voiced_fraction:.5,frame_count:2,voiced_frame_count:1},absolute_difference_hz:null,relative_difference_percent:null}};
 const rows=comparisonRows(event);assert.deepEqual(rows[1],['F0 Hz',null,220]);
 assert.deepEqual(rows[3],['Reliable voiced frames',0,1]);
 const annotation=buildAnnotation(event,'cannot_judge','test only',dataset);
 assert.deepEqual(annotation.f0_comparison,event.f0_comparison);
 const pause={...eventFixture(),category:'new_pauses',judgment_type:'pause',pause_comparison:{old_gap:0,new_gap:.8,old_label:false,new_label:true,threshold_seconds:.46,previous_word:{text:'A',end:1},next_word:{text:'C',start:3},segment_boundary:true,eligible:true}};
 assert.deepEqual(comparisonRows(pause)[1],['Gap seconds',0,.8]);
 assert.deepEqual(buildAnnotation(pause,'unsure','',dataset).pause_comparison,pause.pause_comparison);
 const rms={...eventFixture(),judgment_type:'volume',rms_audit:{applause_overlap:'unknown'}};
 assert.deepEqual(buildAnnotation(rms,'cannot_judge','',dataset).rms_audit,rms.rms_audit);
});

test('annotation contains provenance raw semantics visuals human judgment without mutation',()=>{
 const event=eventFixture();const before=JSON.stringify(event);
 const annotation=buildAnnotation(event,'clearly_emphasized','reviewed',dataset,'2026-10-06T00:00:00Z');
 assert.equal(annotation.event_id,event.event_id);assert.equal(annotation.canonical_word_id,'a');
 assert.equal(annotation.source_start,1);assert.deepEqual(annotation.relevant_acoustic_values,event.acoustic);
 assert.deepEqual(annotation.detector_output,event.detector_output);assert.equal(annotation.manual_judgment,'clearly_emphasized');
 assert.equal(annotation.note,'reviewed');assert.equal(annotation.dataset_id,'dataset');assert.equal(JSON.stringify(event),before);
 assert.throws(()=>buildAnnotation(event,'not_elongated','',dataset),/valid listening judgment/);
 assert.throws(()=>buildAnnotation(event,'','',dataset),/valid listening judgment/);
});

test('judgment groups are complete and export retains only saved explicit annotations',()=>{
 assert.equal(JUDGMENTS.extension.length,4);assert.equal(JUDGMENTS.emphasis.length,4);assert.equal(JUDGMENTS.pause.length,4);assert.equal(JUDGMENTS.f0.length,3);assert.equal(JUDGMENTS.volume.length,3);
 assert.equal(annotationExport({},dataset).annotations.length,0);
 const a=buildAnnotation(eventFixture(),'unsure','',dataset);
 const exported=annotationExport({[a.event_id]:a},dataset);
 assert.equal(exported.annotations.length,1);assert.equal(exported.source_timeline_sha256,'sha');
 assert.equal(exported.schema_version,'validation_annotations_v1');
});

test('validation page loads category event clip and exports explicit judgment locally',async()=>{
 const events=[eventFixture(),{...eventFixture(),event_id:'extension_b',canonical_word_id:'b',category:'extension',judgment_type:'extension'}];
 function element(){return {children:[],events:{},value:'',style:{},hidden:true,paused:true,currentTime:0,open:false,append(e){this.children.push(e)},replaceChildren(){this.children=[]},addEventListener(n,f){(this.events[n]??=[]).push(f)},fire(n){for(const f of this.events[n]??[])f()},pause(){this.paused=true},getAttribute(){return null},click(){this.clicked=true}}}
 const ids=['validation-status','category','event','event-audio','prototype-preview','review','event-title','event-context','clip-context','metrics','judgment','note','annotation-status','previous','next','progress','export','save-judgment','preview-panel'];
 const elements=Object.fromEntries(ids.map(id=>[id,element()]));let cached,blob;
 const context={document:{getElementById:id=>elements[id],createElement:element},location:{href:'http://localhost/frontend/validation.html'},URL:class extends URL{static createObjectURL(){return 'blob:test'}static revokeObjectURL(){}},fetch:async()=>({ok:true,json:async()=>({...dataset,events})}),localStorage:{getItem:()=>null,setItem:(k,v)=>{cached=JSON.parse(v)}},Blob:class{constructor(parts){blob=parts.join('')}},Event:class{}};
 vm.runInNewContext(fs.readFileSync(path.join(__dirname,'../frontend/validation.js'),'utf8'),context);await new Promise(resolve=>setImmediate(resolve));
 assert.match(elements['validation-status'].textContent,/Ready: 2/);assert.equal(elements.category.value,'emphasis');
 assert.equal(elements['event-audio'].src,'http://localhost/data/validation/audio/emphasis/a.wav');
 assert.match(elements.metrics.textContent,/current_detector_output/);assert.equal(elements.export.disabled,true);
 elements['save-judgment'].fire('click');assert.match(elements['annotation-status'].textContent,/Choose a valid/);assert.equal(cached,undefined);
 elements.judgment.value='clearly_emphasized';elements.note.value='heard emphasis';elements['save-judgment'].fire('click');
 assert.equal(cached.annotations.length,1);assert.equal(cached.annotations[0].manual_judgment,'clearly_emphasized');assert.equal(elements.export.disabled,false);
 elements.export.fire('click');assert.equal(JSON.parse(blob).annotations[0].note,'heard emphasis');
 elements.category.value='extension';elements.category.fire('change');assert.match(elements['event-context'].textContent,/extension_b/);
 assert.equal(elements.judgment.value,'');assert.equal(elements['prototype-preview'].src,undefined);
});
