/* Milestone 6.5 diagnostic review; never changes production alignment. */
const ALIGNMENT65_SURVEY='per_interval_v1';
const ALIGNMENT65_SEVERITIES={none:'잘림·침범 없음',mild:'약한 잘림·침범',clear:'뚜렷한 잘림·침범',cannot_judge:'판단하기 어려움'};
function alignment65StorageKey(review) { return (review.survey_version===ALIGNMENT65_SURVEY?'vovi-alignment-6-5r-per-interval-v1-':review.version==='milestone_6_5r'?'vovi-alignment-6-5r-':'vovi-alignment-6-5-') + review.dataset_id; }
function alignment65Intervals(sample){return sample.units.filter(u=>Number.isFinite(u.candidate_start)&&Number.isFinite(u.candidate_end)&&u.candidate_end>u.candidate_start);}
function alignment65PlaybackInterval(sample, kind, unit) {
  if(sample.coordinate_system!=='full_recording_absolute'||sample.audio?.coordinate_system!=='clip_local')throw Error('재생 좌표 정보가 올바르지 않습니다.');
  const source=unit||sample, prefix=unit?kind:kind==='word'?'word':'context';
  const a=source[prefix+'_local_start'],b=source[prefix+'_local_end'];
  const absA=unit?unit[kind+'_start']:sample[kind==='word'?'start':'context_start'];
  const absB=unit?unit[kind+'_end']:sample[kind==='word'?'end':'context_end'];
  const origin=sample.audio.source_start_abs;
  if(a===null&&b===null)return null;
  if(!Number.isFinite(a)||!Number.isFinite(b)||a!==absA-origin||b!==absB-origin||a<0||b<a||b>sample.audio.source_end_abs-origin)throw Error('재생 구간 변환이 일치하지 않습니다.');
  return {start:a,end:b,absoluteStart:absA,absoluteEnd:absB};
}
function alignment65Export(review, drafts) {
  const events = review.samples.filter(s => drafts[s.word_id]).map(s => ({word_id:s.word_id,...drafts[s.word_id]}));
  return {version:review.version||'milestone_6_5',...(review.survey_version?{survey_version:review.survey_version}:{}),dataset_id:review.dataset_id,events,
    completed:events.filter(e=>e.submitted).length,production_promotion:false};
}
function alignment65Complete(sample, event) {
  if(event.survey_version===ALIGNMENT65_SURVEY)return alignment65Intervals(sample).every(u=>{
    const answer=event.interval_judgments?.[u.unit_id];
    return answer && Object.hasOwn(ALIGNMENT65_SEVERITIES,answer.severity) && (answer.severity==='cannot_judge'||Boolean(answer.heard?.trim()));
  });
  return sample.question_keys.every(k => Boolean(event.judgments?.[k])) &&
    sample.recovery_unit_ids.every(k => Boolean(event.unit_judgments?.[k]));
}
async function initializeAlignment65() {
  const get=id=>document.getElementById('alignment-'+id), status=get('status'),audio=get('audio');
  try {
    const response=await fetch('../data/validation/milestone_6_5r_review_set.json',{cache:'no-store'});
    if(!response.ok)throw Error('검증 자료를 불러올 수 없습니다: '+response.status);
    const review=await response.json();review.survey_version=ALIGNMENT65_SURVEY;const key=alignment65StorageKey(review);
    if(review.version!=='milestone_6_5r'||review.playback_model!=='pcm_review_clips')throw Error('이전 검증 버전은 사용할 수 없습니다.');
    let stored={};try{stored=JSON.parse(localStorage.getItem(key)||'{}');}catch{}
    const compatible=stored.version===review.version&&stored.dataset_id===review.dataset_id&&stored.survey_version===ALIGNMENT65_SURVEY;
    let drafts=compatible?stored.drafts||{}:{},position=Math.max(0,Math.min(review.samples.length-1,compatible?stored.position||0:0)),stopAt=null,playToken=0;
    const requestedItem=new URLSearchParams(location.search).get('item');if(requestedItem!==null&&/^\d+$/.test(requestedItem))position=Math.min(review.samples.length-1,Number(requestedItem));
    document.querySelector('h1').textContent='음절 정렬 검증 · Milestone 6.5R';
    const notice=document.createElement('p');notice.textContent='새 설문: 각 음절 구간을 듣고 실제로 들린 소리와 잘림·침범 정도를 기록하세요. 기존 설문 답변은 불러오지 않으며 처음부터 시작합니다. 재생기 시계는 문맥 클립 기준이고 아래 시간은 전체 원본 기준입니다.';get('status').before(notice);
    document.getElementById('alignment65-panel').hidden=false;
    // Keep the existing notes/save controls, replacing only its old single question.
    get('legacy-question').querySelector('legend').textContent='메모 및 제출';get('options').hidden=true;
    get('context').textContent='문맥 음성 재생';get('whole').textContent='단어 전체 재생';
    function tick(){if(stopAt!==null&&audio.currentTime>=stopAt){audio.pause();stopAt=null;}if(!audio.paused)requestAnimationFrame(tick);}
    audio.addEventListener('play',()=>requestAnimationFrame(tick));audio.addEventListener('ended',()=>{stopAt=null;});
    async function play(interval){if(!interval||interval.end<=interval.start)return;const token=++playToken;audio.pause();stopAt=null;
      try{if(audio.readyState<1)await new Promise((resolve,reject)=>{audio.addEventListener('loadedmetadata',resolve,{once:true});audio.addEventListener('error',()=>reject(Error('PCM 음성 로드 실패')),{once:true});});
        if(token!==playToken)return;if(interval.end>audio.duration+1e-6)throw Error('음성 범위를 벗어난 재생 구간');
        const seek=new Promise(resolve=>audio.addEventListener('seeked',resolve,{once:true}));audio.currentTime=interval.start;await seek;
        if(token!==playToken)return;stopAt=interval.end;window.alignment65LastPlayback={canonical_id:review.samples[position].canonical_id,audio_source:audio.currentSrc,...interval};await audio.play();
      }catch(e){status.textContent='재생 실패: '+e.message;}}
    function persist(){try{localStorage.setItem(key,JSON.stringify({version:review.version,survey_version:ALIGNMENT65_SURVEY,dataset_id:review.dataset_id,drafts,position}));}catch{status.textContent='자동 저장이 제한됩니다. JSON 내보내기로 보관해 주세요.';}}
    function collect(){
      const sample=review.samples[position],previous=drafts[sample.word_id]||{};
      const event={survey_version:ALIGNMENT65_SURVEY,interval_judgments:{},note:get('note').value,submitted:previous.submitted||false};
      for(const unit of alignment65Intervals(sample)){
        const heard=document.querySelector(`.alignment65-heard[data-unit-id="${unit.unit_id}"]`);
        const severity=document.querySelector(`.alignment65-severity[data-unit-id="${unit.unit_id}"]:checked`);
        event.interval_judgments[unit.unit_id]={heard:heard?.value||'',severity:severity?.value||null};
      }
      // Editing invalidates submission until the researcher explicitly submits again.
      if(JSON.stringify(event.interval_judgments)!==JSON.stringify(previous.interval_judgments||{})||event.note!==(previous.note||''))event.submitted=false;
      drafts[sample.word_id]=event;persist();return event;
    }
    function radios(name,options,value,className,data){
      return Object.entries(options).map(([code,labelText])=>{
        const label=document.createElement('label'),input=document.createElement('input');input.type='radio';input.name=name;input.value=code;input.className=className;
        Object.assign(input.dataset,data);input.checked=value===code;input.addEventListener('change',collect);
        label.append(input,document.createTextNode(' '+labelText));return label;
      });
    }
    function timeline(sample){
      const candidates=sample.units.filter(u=>u.candidate_start!==null);
      const min=Math.min(sample.start,...candidates.map(u=>u.candidate_start)),max=Math.max(sample.end,...candidates.map(u=>u.candidate_end)),span=max-min||1;
      const track=(label,start,end,kind)=>{const row=document.createElement('div');row.className='alignment65-track';const title=document.createElement('span');title.className='alignment65-label';title.textContent=label;
        const bar=document.createElement('span');bar.className='alignment65-bound '+kind;bar.style.left=100*(start-min)/span+'%';bar.style.width=100*(end-start)/span+'%';bar.title=`${start.toFixed(3)}–${end.toFixed(3)}초`;bar.textContent=label;row.append(title,bar);return row;};
      document.getElementById('alignment65-timeline').replaceChildren(track('단어',sample.start,sample.end,'alignment65-canonical'),...candidates.map(u=>track(u.syllable_text,u.candidate_start,u.candidate_end,'alignment65-candidate')));
    }
    function render(){
      playToken++;audio.pause();stopAt=null;const sample=review.samples[position],event=drafts[sample.word_id]||{};
      audio.src=sample.audio.src;audio.load();
      get('position').textContent=`${position+1} / ${review.samples.length}`;get('word').textContent=sample.text;
      get('timing').textContent=`기존 단어 시간 ${sample.start.toFixed(3)}–${sample.end.toFixed(3)}초 · 문맥 ${sample.context_start.toFixed(3)}–${sample.context_end.toFixed(3)}초`;
      get('limitations').textContent='후보 시간과 현재 데이터의 적용 시간을 구분하여 확인합니다. 숫자·영문은 한국어 음절로 가정하지 않습니다.';
      get('context').onclick=()=>play(alignment65PlaybackInterval(sample,'context'));get('whole').onclick=()=>play(alignment65PlaybackInterval(sample,'word'));
      get('whole').disabled=sample.end<=sample.start;
      if(sample.end<=sample.start)get('limitations').textContent+=' 기존 단어 시간이 0 ms이므로 단어 전체 재생은 불가능합니다. 문맥과 후보 구간으로 확인해 주세요. 시간을 임의로 늘리지 않습니다.';
      const unitRows=sample.units.map((unit,index)=>{
        const row=document.createElement('div');row.className='alignment65-unit-row';row.dataset.unitId=unit.unit_id;
        const candidate=unit.candidate_start===null?'후보 구간 없음':`${unit.candidate_start.toFixed(3)}–${unit.candidate_end.toFixed(3)}초 (${((unit.candidate_end-unit.candidate_start)*1000).toFixed(0)} ms)`;
        const applied=unit.accepted_start===null?'현재 적용 구간 없음':`${unit.accepted_start.toFixed(3)}–${unit.accepted_end.toFixed(3)}초 (${((unit.accepted_end-unit.accepted_start)*1000).toFixed(0)} ms)`;
        const text=document.createElement('p');text.textContent=`${index+1}번째 음절 ‘${unit.syllable_text}’ · 평가 구간 ${candidate} · ${applied}`;
        if(unit.shorter_than_40ms){row.classList.add('alignment65-short-unit');const badge=document.createElement('strong');badge.className='alignment65-short-badge';badge.textContent='40 ms 미만';row.append(badge);}
        const button=document.createElement('button');button.className='alignment65-candidate-play';button.textContent='이 음절 구간 듣기';button.disabled=unit.candidate_start===null;button.dataset.unitId=unit.unit_id;
        button.onclick=()=>play(alignment65PlaybackInterval(sample,'candidate',unit));row.append(text,button);
        if(unit.accepted_start!==null){const accepted=document.createElement('button');accepted.textContent='현재 적용 구간 듣기';accepted.className='alignment65-accepted-play';accepted.dataset.unitId=unit.unit_id;accepted.onclick=()=>play(alignment65PlaybackInterval(sample,'accepted',unit));row.append(accepted);}
        if(Number.isFinite(unit.candidate_start)&&Number.isFinite(unit.candidate_end)&&unit.candidate_end>unit.candidate_start){
          const answer=event.interval_judgments?.[unit.unit_id]||{},label=document.createElement('label'),heard=document.createElement('input');
          label.className='alignment65-heard-label';label.textContent='실제로 어떻게 들리나요? ';heard.type='text';heard.className='alignment65-heard';heard.dataset.unitId=unit.unit_id;heard.value=answer.heard||'';heard.placeholder='예: 향후 / 읍 / 소리 일부만 들림';heard.addEventListener('input',collect);label.append(heard);row.append(label);
          const field=document.createElement('fieldset'),legend=document.createElement('legend');field.className='alignment65-question';legend.textContent='이 구간의 잘림·침범 정도';field.append(legend,...radios('alignment65-severity-'+unit.unit_id,ALIGNMENT65_SEVERITIES,answer.severity,'alignment65-severity',{unitId:unit.unit_id}));row.append(field);
        }else{const help=document.createElement('p');help.textContent='재생 가능한 음절 구간이 없어 평가 대상에서 제외됩니다.';row.append(help);}
        return row;
      });get('units').replaceChildren(...unitRows);timeline(sample);
      document.getElementById('alignment65-questions').replaceChildren();document.getElementById('alignment65-unit-questions').replaceChildren();
      get('limitations').textContent+=' 각 평가 구간에서 들린 소리를 입력하고 정도를 선택하세요. 약한: 조금 잘리거나 이웃 소리가 조금 섞임. 뚜렷한: 음절의 중요한 부분이 빠지거나 이웃 음절이 상당 부분 포함됨. 자연스러운 연음만으로 오류로 판단하지 마세요. 판단하기 어려움은 소리 입력 없이 제출할 수 있습니다.';
      get('note').value=event.note||'';get('diagnostics').closest('details').hidden=!event.submitted;
      get('diagnostics').textContent=JSON.stringify({설명:'posterior는 CTC 목표 토큰의 사후확률이며 경계 정확도의 신뢰도는 아닙니다. 아래 분류는 소프트웨어 진단입니다.',categories:sample.categories,units:sample.units},null,2);
      let debug=document.getElementById('alignment65-playback-debug');if(new URLSearchParams(location.search).get('debug')==='1'){
        if(!debug){debug=document.createElement('pre');debug.id='alignment65-playback-debug';get('timing').after(debug);}
        debug.textContent=JSON.stringify({canonical_id:sample.canonical_id,text:sample.text,source_audio:review.source,audio:sample.audio,
          word_absolute:[sample.start,sample.end],word_local:[sample.word_local_start,sample.word_local_end],context_absolute:[sample.context_start,sample.context_end],
          context_local:[sample.context_local_start,sample.context_local_end],candidates:sample.units.map(u=>({id:u.unit_id,absolute:[u.candidate_start,u.candidate_end],local:[u.candidate_local_start,u.candidate_local_end]}))},null,2);
      }
      get('prev').disabled=position===0;get('next').disabled=position===review.samples.length-1;
      status.textContent=`새 음절 검증 준비 완료: ${review.samples.length}개 단어 · 제출 ${Object.values(drafts).filter(e=>e.submitted).length}개 · 자동 저장됨`;
      persist();
    }
    get('note').addEventListener('input',collect);
    get('prev').onclick=()=>{collect();if(position>0){position--;render();}};get('next').onclick=()=>{collect();if(position<review.samples.length-1){position++;render();}};
    get('save').textContent='이 항목의 구간 판단 제출';get('save').onclick=()=>{const event=collect();if(!alignment65Complete(review.samples[position],event)){status.textContent='모든 재생 가능한 음절에 들린 소리와 잘림·침범 정도를 입력해 주세요. 판단하기 어려움은 소리 입력을 생략할 수 있습니다.';return;}
      event.submitted=true;persist();render();status.textContent='판단 제출됨 · 자동 저장됨';};
    get('export').onclick=()=>{collect();const data=alignment65Export(review,drafts),url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));
      const link=document.createElement('a');link.href=url;link.download='milestone_6_5r_interval_annotations.json';link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};
    render();
  }catch(error){status.textContent='검증 불러오기 실패: '+error.message;}
}
if(typeof document!=='undefined'){
  const version=new URLSearchParams(location.search).get('review');
  if(version==='milestone_6_5r')initializeAlignment65();
  if(version==='milestone_6_5'){document.getElementById('alignment-status').textContent='이전 Milestone 6.5 검증 버전은 재생 오류로 무효입니다. 이 버전으로 판단하지 마세요. 수정 버전: ?review=milestone_6_5r';for(const button of document.querySelectorAll('button'))button.disabled=true;document.getElementById('alignment-audio').hidden=true;}
}
if(typeof module!=='undefined')module.exports={alignment65StorageKey,alignment65Export,alignment65Complete,alignment65PlaybackInterval,alignment65Intervals,ALIGNMENT65_SURVEY};
