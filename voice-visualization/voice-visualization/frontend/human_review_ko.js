/* Korean staged researcher workflow; production data are read-only. */
const REVIEW_KO_VERSION = 'milestone_5_7r';
const KO_CATEGORIES = {continuous_only_f0:'연속 추적 F0 검출 사례',f0_disagreement:'F0 추정값 차이',new_pause:'새로 복원된 휴지',weight_900:'높은 RMS · 글자 굵기 900',emphasis:'강조 발화',extension:'늘여 말하기'};
const KO_QUESTIONS = {
 clearly_voiced:'목표 구간에서 실제로 음높이를 판단할 수 있는 유성 발화가 들립니까?',
 f0_plausibility:'연속 추적 방식이 추정한 음높이는 실제 발화의 음높이와 대체로 맞는 것 같습니까?',
 estimate_preference:'실제 발화의 음높이와 더 가까워 보이는 추정값은 무엇입니까?',
 pause_character:'목표 단어 앞의 발화 간격은 어떻게 들립니까?',
 ellipsis_justified:"이 위치에 '…'를 표시하는 것이 음향적으로 타당해 보입니까?",
 rms_source:'이 구간의 RMS가 높게 측정된 주된 원인은 무엇으로 들립니까?',
 weight_defensible:'배경음이나 박수를 제외하고 발화 자체만 보았을 때, 글자 굵기 900으로 표현할 만큼 큰 발화라고 판단됩니까?',
 emphasis:'목표 단어가 주변 발화보다 강조되어 들립니까?',
 extension:'목표 단어에서 특정 음절을 평소보다 길게 끌어 발음한 것이 들립니까?',
};
const KO_OPTIONS = {
 clearly:'예, 분명히 들림',partly:'어느 정도 들림',no:'아니오',yes:'예',unsure:'판단하기 어려움',cannot_judge:'판단하기 어려움',
 plausible:'타당함',questionable:'다소 의심스러움',clearly_implausible:'명백히 부자연스러움',
 estimate_a:'추정값 A',estimate_b:'추정값 B',both_plausible:'둘 다 타당함',neither_plausible:'둘 다 부자연스러움',
 clearly_meaningful:'의미 있는 휴지가 분명함',noticeable_unclear:'휴지가 느껴지지만 의미적 중요성은 불분명함',ordinary_spacing:'일반적인 발화 간격 정도임',not_perceptible:'휴지가 거의 느껴지지 않음',
 loud_speech:'발화 자체가 큼',speech_plus_applause:'발화와 박수가 함께 들림',speech_plus_background:'발화와 다른 배경음이 함께 들림',non_speech_dominant:'박수 또는 비음성 소리가 주로 들림',transient_noise:'순간적인 잡음/충격음',unclear:'판단하기 어려움',
 clearly_emphasized:'분명히 강조됨',possibly_emphasized:'어느 정도 강조됨',not_emphasized:'강조되지 않음',
 clearly_elongated:'분명히 늘여 말함',possibly_elongated:'어느 정도 늘여 말함',not_elongated:'일반적인 발화 길이임',
};
const KO_HELP = {
 continuous_only_f0:'기존 구간별 분석에서는 음높이를 얻지 못했지만 연속 추적 방식에서는 F0가 검출된 사례입니다. 먼저 음성만 듣고 유성 발화가 존재하는지 판단한 뒤, 추정값과 기준음을 확인하세요.',
 f0_disagreement:'두 방식 모두 F0를 추정했지만 값에 차이가 있는 사례입니다. 유성 발화를 먼저 판단하고, A/B의 알고리즘 정체를 모른 상태에서 실제 음성과 더 가까운 값을 판단하세요.',
 new_pause:'음성 인식의 구간 경계를 넘어 새로 계산된 발화 간격입니다. 실제로 의미 있는 휴지인지 청취하여 판단하세요.',
 weight_900:'RMS가 매우 높아 글자 굵기 900으로 매핑된 사례입니다. 높은 RMS가 실제 발화 음량 때문인지 박수·잡음 등의 비음성 성분 때문인지 구분하세요.',
 emphasis:'자동 시스템이 강조 발화로 감지한 사례입니다. 주변 발화보다 음높이·음량 또는 발화 방식이 두드러지는지 판단하세요.',
 extension:'자동 시스템이 늘여 말하기로 감지한 사례입니다. 단어 또는 단어 안의 특정 음절을 평소보다 길게 끌어서 발음하는 경우를 의미합니다. 단어 자체가 길어서 발화 시간이 긴 것과는 다릅니다.',
};
function koOption(key,value) { return value === 'maybe' ? key === 'weight_defensible' ? '어느 정도 그렇다고 볼 수 있음' : '어느 정도 타당함' : KO_OPTIONS[value]; }
function validReferenceFrequency(value,bounds) { return typeof value==='number' && Number.isFinite(value) && value>0 && value>=bounds.min && value<=bounds.max; }
let activeReferenceContext;
async function playReferenceTone(frequency,bounds,contextFactory) {
 if(!validReferenceFrequency(frequency,bounds)) throw new Error('유효한 F0 값이 없어 기준음을 재생할 수 없습니다.');
 if(activeReferenceContext?.close && activeReferenceContext.state!=='closed') await activeReferenceContext.close();
 const context=contextFactory ? contextFactory() : new (window.AudioContext || window.webkitAudioContext)();
 activeReferenceContext=context;
 if(context.resume) await context.resume();
 const oscillator=context.createOscillator(),gain=context.createGain(),start=context.currentTime;
 oscillator.type='sine';oscillator.frequency.setValueAtTime(frequency,start);
 gain.gain.setValueAtTime(0,start);gain.gain.linearRampToValueAtTime(.04,start+.03);
 gain.gain.setValueAtTime(.04,start+.77);gain.gain.linearRampToValueAtTime(0,start+.8);
 oscillator.connect(gain);gain.connect(context.destination);oscillator.onended=()=>{if(activeReferenceContext===context)activeReferenceContext=null;if(context.state!=='closed')context.close?.()?.catch?.(()=>{});};
 oscillator.start(start);oscillator.stop(start+.8);
 return {frequency_hz:frequency,duration_seconds:.8,gain:.04,fade_seconds:.03};
}
function koQuestions(event,dataset) { return Object.assign({},...event.categories.map(c=>dataset.questions[c])); }
function koComplete(event,a,dataset) {
 if(!a?.submitted) return false;
 const pitch=event.categories.some(c=>['continuous_only_f0','f0_disagreement'].includes(c));
 return Object.entries(koQuestions(event,dataset)).every(([k,options])=>options.includes(a.judgments[k])) && (!pitch || a.stages.voicing_submitted && a.stages.pitch_values_revealed);
}
function koExport(annotations,dataset) {
 const events=Object.values(annotations).sort((a,b)=>a.event_id.localeCompare(b.event_id));
 return {review_version:REVIEW_KO_VERSION,workflow_version:REVIEW_KO_VERSION,UI_language:'ko',reviewer:null,dataset_id:dataset.dataset_id,
  source_timeline_sha256:dataset.source_timeline_sha256,selected_unique:dataset.events.length,
  completed:events.filter(a=>koComplete(dataset.events.find(e=>e.event_id===a.event_id),a,dataset)).length,events};
}
function koreanDiagnostics(event) {
 const status=v=>v?'감지됨':'감지되지 않음',number=v=>v===null||v===undefined?'값 없음':String(v);
 return {'단어':event.word,'시작 시간 (초)':event.start,'종료 시간 (초)':event.end,'발화 길이 (초)':event.duration,'발화 간격 (초)':event.gap_before,
 'RMS':event.rms,'기존 구간별 F0 (Hz)':number(event.legacy_f0_hz),'연속 추적 F0 (Hz)':number(event.continuous_f0_hz),
 '기존 구간별 유성 프레임 수':event.legacy_voiced_support.voiced_frame_count,'연속 추적 유성 프레임 수':event.continuous_voiced_support.voiced_frame_count,
 '연속 추적 유성 프레임 비율':event.continuous_voiced_support.voiced_fraction,'강조 감지':status(event.emphasis),'늘여 말하기 감지':status(event.extension),'휴지 감지':status(event.pause_before),
 '글자 굵기':event.font_weight,'색상 매핑':event.visual.color,'휴지 판정 기준 (초)':event.thresholds.pause_gap_seconds,
 '강조 음높이 판정 기준 (Hz)':event.thresholds.emphasis_pitch_hz,'강조 RMS 판정 기준':event.thresholds.emphasis_rms,
 '늘여 말하기 음절당 발화 길이 기준 (초)':event.thresholds.extension_duration_per_syllable,'늘여 말하기 최소 RMS 기준':event.thresholds.extension_min_rms};
}
async function initializeKoreanReview() {
 const el=id=>document.getElementById(id),status=el('validation-status'),audio=el('event-audio');
 try {
  const url=new URL('../data/validation/milestone_5_7r_review_set.json',location.href),response=await fetch(url);
  if(!response.ok) throw new Error('검증 항목을 불러올 수 없습니다. 새 검증 세트를 준비한 뒤 로컬 서버에서 열어주세요.');
  const dataset=await response.json();
  if(dataset.review_version!==REVIEW_KO_VERSION || !dataset.dataset_id || dataset.events.length!==56) throw new Error('새 검증 버전의 항목 정보가 올바르지 않습니다.');
  const storageKey='vovi-human-review-'+REVIEW_KO_VERSION+'-'+dataset.dataset_id;
  let annotations={},index=0,controls={},revealed=false;
  try {
   const cached=JSON.parse(localStorage.getItem(storageKey)||'null');
   if(cached?.review_version===REVIEW_KO_VERSION && cached.dataset_id===dataset.dataset_id) {
    index=Math.max(0,Math.min(55,Number.isInteger(cached.position)?cached.position:0));
    for(const a of cached.events||[]) {
     const event=dataset.events.find(e=>e.event_id===a.event_id);
     if(event && a.canonical_id===event.canonical_id && JSON.stringify(a.categories)===JSON.stringify(event.categories) && JSON.stringify(a.estimate_order)===JSON.stringify(event.estimate_order) && Object.entries(a.judgments||{}).every(([k,v])=>koQuestions(event,dataset)[k]?.includes(v))) annotations[a.event_id]=a;
    }
   }
  } catch { status.textContent='저장된 응답을 읽을 수 없습니다. 새 응답을 JSON으로 내보내 보관하세요.'; }
  el('human-controls').hidden=false;el('human-judgment').hidden=false;el('legacy-judgment').hidden=true;el('preview-panel').hidden=true;
  el('category').hidden=true;document.querySelector('label[for="category"]').hidden=true;
  for(const id of ['note','save-judgment','annotation-status']) el('human-judgment').append(el(id));
  el('audio-toggle').hidden=false;el('save-judgment').textContent='응답 제출';
  const current=()=>dataset.events[index];
  const isPitch=e=>e.categories.some(c=>['continuous_only_f0','f0_disagreement'].includes(c));
  const record=()=> {
   const e=current();return annotations[e.event_id] ||= {event_id:e.event_id,canonical_id:e.canonical_id,categories:e.categories,estimate_order:e.estimate_order,
    judgments:{},note:'',submitted:false,stages:{voicing_submitted:false,pitch_values_revealed:false},reference_tone_usage:[],review_mode:el('review-mode').value,
    diagnostic_exposed_before_judgment:false,automatic_values_seen_before_submission:false};
  };
  const persist=()=>{try{localStorage.setItem(storageKey,JSON.stringify({...koExport(annotations,dataset),position:index}));}catch{el('annotation-status').textContent='브라우저에 저장할 수 없습니다. 지금 JSON을 내보내세요.';}};
  const progress=()=>{
   const n=koExport(annotations,dataset).completed;
   el('progress').textContent=`검증 완료: ${n} / 56\n남은 항목: ${56-n}`;
   el('human-position').textContent=`현재 항목: ${index+1} / 56 · ${current().categories.map(c=>KO_CATEGORIES[c]).join(', ')}`;
   el('export').disabled=Object.keys(annotations).length===0;
  };
  const renderDiagnostics=()=>{
   const e=current(),a=annotations[e.event_id],pitch=isPitch(e),diagnostic=el('review-mode').value==='diagnostic';
   // Diagnostic mode still cannot bypass voicing submission in F0 tasks.
   const permitted=!pitch || Boolean(a?.stages.pitch_values_revealed);
   const visible=permitted && (revealed || diagnostic) && (!e.categories.includes('f0_disagreement') || Boolean(a?.submitted));
   if(diagnostic && visible && !a?.submitted) {record().diagnostic_exposed_before_judgment=true;record().automatic_values_seen_before_submission=true;}
   el('metrics').textContent=visible?JSON.stringify(koreanDiagnostics(e),null,2):'자동 분석 결과가 숨겨져 있습니다. 해당 단계의 응답을 제출한 뒤 확인하세요.';
   el('reveal').disabled=pitch?!a?.stages.voicing_submitted || a?.stages.pitch_values_revealed&&!a?.submitted:!a?.submitted;
   el('reveal').textContent=pitch && !a?.stages.pitch_values_revealed?'추정값과 기준음 확인':e.categories.includes('f0_disagreement') && !a?.submitted?'판단을 제출한 뒤 알고리즘 정보 확인':revealed?'자동 분석 결과 숨기기':e.categories.includes('f0_disagreement')?'알고리즘 정보 보기':'자동 분석 결과 보기';
   if(e.categories.includes('f0_disagreement') && a?.stages.pitch_values_revealed && visible) el('comparison').textContent+=` · A = ${e.estimate_order[0]==='legacy'?'기존 구간별 F0':'연속 추적 F0'}, B = ${e.estimate_order[1]==='legacy'?'기존 구간별 F0':'연속 추적 F0'}`;
  };
  const renderTone=()=>{
   const e=current(),a=annotations[e.event_id],panel=el('tone-panel');panel.replaceChildren();el('comparison').replaceChildren();
   panel.hidden=!isPitch(e)||!a?.stages.pitch_values_revealed;
   if(panel.hidden) return;
   const entries=e.categories.includes('f0_disagreement')?e.estimate_order.map((method,i)=>[i?'B':'A',e[method+'_f0_hz']]):[['continuous',e.continuous_f0_hz]];
   el('comparison').textContent=entries.map(([name,f])=>`${name==='continuous'?'연속 추적 F0':'추정값 '+name}: ${validReferenceFrequency(f,dataset.pitch_bounds)?f.toFixed(1)+' Hz':'값 없음'}`).join(' · ');
   if(e.categories.includes('continuous_only_f0')) el('comparison').textContent+=` · 유성 프레임 수: ${e.continuous_voiced_support.voiced_frame_count} · 유성 프레임 비율: ${e.continuous_voiced_support.voiced_fraction.toFixed(3)} · 발화 길이: ${e.duration.toFixed(3)}초`;
   for(const [name,f] of entries) {
    const button=document.createElement('button');button.type='button';button.id='tone-'+name;
    button.textContent=name==='continuous'?'추정 F0 기준음 듣기':`추정값 ${name} 기준음 듣기`;button.disabled=!validReferenceFrequency(f,dataset.pitch_bounds);
    button.addEventListener('click',async()=>{try{audio.pause();await playReferenceTone(f,dataset.pitch_bounds);record().reference_tone_usage.push({estimate:name,frequency_hz:f,used_at:new Date().toISOString()});persist();}catch{el('annotation-status').textContent='기준음을 재생할 수 없습니다. 브라우저의 오디오 지원과 재생 설정을 확인하세요.';}});panel.append(button);
    if(button.disabled){const warning=document.createElement('p');warning.textContent='유효한 F0 값이 없어 기준음을 재생할 수 없습니다.';panel.append(warning);}
   }
   const help=document.createElement('p');help.textContent='기준음은 음높이 비교를 위한 보조 도구이며 실제 음성의 음색을 재현하지 않습니다. 주파수 비교를 위한 순수 사인파로, 사람 목소리의 음색이나 억양을 재현하지 않습니다.';panel.append(help);
  };
  const draft=(key,value)=>{
   const a=record();a.submitted=false;a.note=el('note').value;a.review_mode=el('review-mode').value;
   if(key) {if(value)a.judgments[key]=value;else delete a.judgments[key];}
   if(key==='clearly_voiced') {a.stages.voicing_submitted=false;a.stages.pitch_values_revealed=false;delete a.judgments.f0_plausibility;delete a.judgments.estimate_preference;revealed=false;renderQuestions();}
   if(revealed) {a.diagnostic_exposed_before_judgment=true;a.automatic_values_seen_before_submission=true;}
   a.annotated_at=new Date().toISOString();el('annotation-status').textContent="임시 응답이 자동 저장되었습니다. 해당 항목의 질문에 모두 답한 뒤 '응답 제출'을 눌러주세요.";
   renderTone();renderDiagnostics();progress();persist();
  };
  const renderQuestions=()=>{
   const e=current(),a=annotations[e.event_id];controls={};el('human-questions').replaceChildren();
   const questions=koQuestions(e,dataset);
   const ordered=Object.entries(questions).sort(([ka],[kb])=>ka==='clearly_voiced'?-1:kb==='clearly_voiced'?1:0);
   for(const [key,options] of ordered) {
    if(isPitch(e)&&!a?.stages.pitch_values_revealed&&key!=='clearly_voiced')continue;
    if(['f0_plausibility','estimate_preference'].includes(key) && !a?.stages.pitch_values_revealed) continue;
    const label=document.createElement('label');label.htmlFor='human-'+key;label.textContent=KO_QUESTIONS[key];
    const select=document.createElement('select');select.id='human-'+key;
    const empty=document.createElement('option');empty.value='';empty.textContent='응답을 선택하세요';select.append(empty);
    for(const value of options) {const option=document.createElement('option');option.value=value;option.textContent=koOption(key,value);select.append(option);}
    select.value=a?.judgments[key]||'';select.addEventListener('change',()=>draft(key,select.value));controls[key]=select;el('human-questions').append(label,select);
   }
   el('save-judgment').textContent=isPitch(e)&&!a?.stages.voicing_submitted?'유성 발화 응답 제출 (1차)':'응답 제출';
  };
  const show=()=>{
   const e=current();revealed=false;audio.pause();audio.src=new URL(e.clip.audio_path,url).href;
   el('review').hidden=false;el('event').value=e.event_id;el('event-title').textContent=e.word;
   el('event-context').textContent=`원본 시점: ${e.start.toFixed(2)}–${e.end.toFixed(2)}초`;
   el('category-help').textContent=e.categories.map(c=>KO_HELP[c]).join('\n');
   el('target-context').replaceChildren();
   const before=document.createElement('span');before.textContent='이전 단어: '+(e.previous_word?.text||'(없음)')+(e.categories.includes('new_pause')?' [발화 간격] ':' · 목표 단어: ');
   const target=document.createElement('strong');target.textContent=e.word;const after=document.createElement('span');after.textContent=' · 다음 단어: '+(e.next_word?.text||'(없음)');el('target-context').append(before,target,after);
   el('clip-context').textContent=`원본 청취 구간: ${e.clip.source_start.toFixed(2)}–${e.clip.source_end.toFixed(2)}초 · 목표 구간은 재생 시작 ${e.clip.event_offset_seconds.toFixed(2)}초 뒤입니다. 원본 음성을 가공하지 않았습니다.`;
   el('note').value=annotations[e.event_id]?.note||'';el('annotation-status').textContent=annotations[e.event_id]?.submitted?'제출한 응답을 불러왔습니다.':'아직 제출하지 않았습니다. 임시 응답은 자동 저장됩니다.';
   el('previous').disabled=index===0;el('next').disabled=index===55;
   renderQuestions();renderTone();renderDiagnostics();progress();persist();
  };
  for(const [i,e] of dataset.events.entries()) {const option=document.createElement('option');option.value=e.event_id;option.textContent=`${i+1}. ${e.word} (${e.start.toFixed(2)}초)`;el('event').append(option);}
  const move=step=>{if(dataset.events[index+step]){index+=step;show();}};
  el('event').addEventListener('change',()=>{index=dataset.events.findIndex(e=>e.event_id===el('event').value);show();});
  el('previous').addEventListener('click',()=>move(-1));el('next').addEventListener('click',()=>move(1));el('note').addEventListener('input',()=>draft());
  el('review-mode').addEventListener('change',()=>{revealed=false;renderTone();renderDiagnostics();persist();});
  el('reveal').addEventListener('click',()=>{
   const e=current(),a=annotations[e.event_id];
   if(isPitch(e)&&a?.stages.voicing_submitted&&!a.stages.pitch_values_revealed){a.stages.pitch_values_revealed=true;a.stages.revealed_at=new Date().toISOString();renderQuestions();}
   else if(a?.submitted){revealed=!revealed;}
   renderTone();renderDiagnostics();persist();
  });
  el('save-judgment').addEventListener('click',()=>{
   const e=current(),a=record();a.note=el('note').value;
   if(isPitch(e)&&!a.stages.voicing_submitted) {
    if(!a.judgments.clearly_voiced){el('annotation-status').textContent='유성 발화 여부를 먼저 선택하세요.';return;}
    a.stages.voicing_submitted=true;a.stages.voicing_submitted_at=new Date().toISOString();
    el('annotation-status').textContent='1차 응답이 제출되었습니다. 추정값과 기준음을 확인한 뒤 음높이를 평가하세요.';renderQuestions();renderDiagnostics();persist();return;
   }
   if(Object.entries(koQuestions(e,dataset)).some(([key,options])=>!options.includes(a.judgments[key]))||isPitch(e)&&!a.stages.pitch_values_revealed){el('annotation-status').textContent='추정값 공개를 포함하여 해당 항목의 모든 질문에 답해주세요.';return;}
   a.submitted=true;a.annotated_at=new Date().toISOString();el('annotation-status').textContent='응답이 제출되어 자동 저장되었습니다.';renderTone();renderDiagnostics();progress();persist();
  });
  el('export').addEventListener('click',()=>{
   const blob=new Blob([JSON.stringify(koExport(annotations,dataset),null,2)+'\n'],{type:'application/json'}),link=document.createElement('a'),objectURL=URL.createObjectURL(blob);
   link.href=objectURL;link.download='milestone_5_7r_annotations.json';link.click();URL.revokeObjectURL(objectURL);el('annotation-status').textContent='검증 결과 JSON을 내보냈습니다. 다운로드한 파일을 보관하세요.';
  });
  const toggle=()=>audio.paused?audio.play().catch(()=>{el('annotation-status').textContent='음성을 재생할 수 없습니다. 로컬 서버와 오디오 파일을 확인하세요.';}):audio.pause();
  el('audio-toggle').addEventListener('click',toggle);
  for(const type of ['play','pause']) audio.addEventListener(type,()=>{el('audio-toggle').textContent=audio.paused?'재생':'일시정지';});
  audio.addEventListener('error',()=>{status.textContent='음성을 불러올 수 없습니다. 로컬 서버와 청취 파일을 확인하세요.';});
  document.addEventListener('keydown',e=>{
   if(['INPUT','SELECT','TEXTAREA','BUTTON'].includes(e.target?.tagName))return;
   if(e.code==='Space'){e.preventDefault();toggle();}if(e.key==='ArrowLeft'){e.preventDefault();move(-1);}if(e.key==='ArrowRight'){e.preventDefault();move(1);}
   if(/^[1-9]$/.test(e.key)){const control=Object.values(controls).find(c=>!c.value);if(control?.options[Number(e.key)]){control.value=control.options[Number(e.key)].value;control.dispatchEvent(new Event('change'));}}
  });
  show();status.textContent='새 한국어 검증이 준비되었습니다. 56개 항목의 청취 응답이 필요합니다.';
 } catch {status.textContent='검증 항목을 불러올 수 없습니다. 새 검증 세트를 준비하고 로컬 서버에서 다시 열어주세요.';}
}
if(typeof module!=='undefined')module.exports={REVIEW_KO_VERSION,KO_CATEGORIES,KO_QUESTIONS,KO_OPTIONS,KO_HELP,koOption,validReferenceFrequency,playReferenceTone,koComplete,koExport,initializeKoreanReview,koreanDiagnostics};
