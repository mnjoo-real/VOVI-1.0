/* Researcher review only. No production writes or automatic human judgments. */
const HUMAN_QUESTION_TEXT = {
  f0_plausibility: 'Does the estimated pitch appear plausible for the voiced speech in this event?',
  clearly_voiced: 'Is there clearly voiced speech in the target interval?',
  estimate_preference: 'Which estimate appears more plausible?',
  pause_character: 'How would you characterize the silence before the target word?',
  ellipsis_justified: 'Does displaying an ellipsis here seem acoustically justified?',
  rms_source: 'What appears to be responsible for the high RMS?',
  weight_defensible: 'Does font weight 900 appear acoustically defensible for the speech itself?',
  emphasis: 'Does the target word sound emphasized relative to its surrounding speech?',
  extension: 'Does the target word contain noticeably elongated speech?',
};
const HUMAN_OPTION_LABELS = {
  clearly_meaningful: 'Clearly meaningful pause', noticeable_unclear: 'Noticeable pause but meaning unclear',
  ordinary_spacing: 'Ordinary spacing / boundary', not_perceptible: 'No perceptible pause',
  speech_plus_applause: 'Speech plus applause', speech_plus_background: 'Speech plus other background sound',
  non_speech_dominant: 'Applause/non-speech dominant', transient_noise: 'Transient/noise',
  estimate_a: 'Estimate A', estimate_b: 'Estimate B',
};

function humanQuestions(event, dataset) {
  return Object.assign({}, ...event.categories.map(category => dataset.questions[category]));
}
function completeHumanJudgments(event, judgments, dataset) {
  const questions = humanQuestions(event, dataset);
  return Object.keys(judgments).every(key => questions[key]?.includes(judgments[key])) &&
    Object.entries(questions).every(([key, options]) => options.includes(judgments[key]));
}
function humanAnnotation(event, judgments, note, dataset, mode, exposed, submitted = true) {
  const questions = humanQuestions(event, dataset);
  if (Object.entries(judgments).some(([key, value]) => !questions[key]?.includes(value))) throw new Error('Invalid category/judgment');
  if (submitted && !completeHumanJudgments(event, judgments, dataset)) throw new Error('Answer every applicable question before submitting');
  return {event_id: event.event_id, canonical_id: event.canonical_id, categories: event.categories,
    judgments: {...judgments}, note: note || '', estimate_order: event.estimate_order,
    review_mode: mode, automatic_values_seen_before_submission: exposed,
    submitted, annotated_at: new Date().toISOString()};
}
function humanExport(annotations, dataset) {
  const events = Object.values(annotations).sort((a,b) => a.event_id.localeCompare(b.event_id));
  return {review_version: '5.7', reviewer: null, dataset_id: dataset.dataset_id,
    source_timeline_sha256: dataset.source_timeline_sha256,
    completed: events.filter(a => a.submitted && completeHumanJudgments(dataset.events.find(e=>e.event_id===a.event_id),a.judgments,dataset)).length,
    events};
}

async function initializeHumanReview() {
  const el = id => document.getElementById(id);
  const status = el('validation-status'), audio = el('event-audio');
  try {
    const packageURL = new URL('../data/validation/milestone_5_7_review_set.json', location.href);
    const response = await fetch(packageURL);
    if (!response.ok) throw new Error('Review set missing; run scripts/prepare_human_validation.py');
    const dataset = await response.json();
    if (dataset.review_version !== '5.7' || !dataset.dataset_id || !dataset.events?.length || new Set(dataset.events.map(e=>e.event_id)).size !== dataset.events.length) throw new Error('Malformed 5.7 review set');
    const storageKey = 'vovi-human-5-7-' + dataset.dataset_id;
    let annotations = {}, index = 0, controls = {}, revealed = false, shownBefore = {};
    try {
      const cached = JSON.parse(localStorage.getItem(storageKey) || 'null');
      if (cached?.dataset_id === dataset.dataset_id) {
        index = Math.max(0, Math.min(dataset.events.length-1,cached.position || 0));
        for (const a of cached.events || []) {
          const event = dataset.events.find(e=>e.event_id===a.event_id);
          if (event && Object.entries(a.judgments || {}).every(([k,v])=>humanQuestions(event,dataset)[k]?.includes(v))) annotations[a.event_id] = a;
        }
        shownBefore = cached.shown_before || {};
      }
    } catch { status.textContent = 'Cache unreadable; export new judgments when finished.'; }
    el('human-controls').hidden = false; el('human-judgment').hidden = false;
    el('legacy-judgment').hidden = true; el('judgment').hidden = true;
    // Reuse the existing note, submit button and annotation status outside legacy fieldset.
    for (const id of ['note','save-judgment','annotation-status']) el('human-judgment').append(el(id));
    el('save-judgment').textContent = 'Submit judgments';
    el('preview-panel').hidden = true; // Styled captions would reveal automatic answers.
    el('category').hidden = true;
    document.querySelector('label[for="category"]').hidden = true;
    const current = () => dataset.events[index];
    const completed = () => Object.values(annotations).filter(a => a.submitted && completeHumanJudgments(dataset.events.find(e=>e.event_id===a.event_id),a.judgments,dataset)).length;
    const persist = () => {
      try { localStorage.setItem(storageKey, JSON.stringify({...humanExport(annotations,dataset),position:index,shown_before:shownBefore})); }
      catch { el('annotation-status').textContent = 'Storage unavailable; export now to preserve answers.'; }
    };
    const progress = () => {
      const count = completed();
      el('progress').textContent = `Completed ${count} / ${dataset.events.length}; remaining ${dataset.events.length-count}. Drafts do not count as submitted.`;
      el('human-position').textContent = `Event ${index+1} / ${dataset.events.length} | Categories: ${current().categories.join(', ')}`;
      el('export').disabled = Object.keys(annotations).length === 0;
    };
    const displayAnswers = () => {
      const event = current(), diagnostic = el('review-mode').value === 'diagnostic';
      const visible = diagnostic || revealed;
      if (diagnostic && !annotations[event.event_id]?.submitted) shownBefore[event.event_id] = true;
      el('metrics').textContent = visible ? JSON.stringify(event,null,2) : 'Automatic values hidden. Submit your judgments, then reveal.';
      el('comparison').replaceChildren();
      if (event.categories.includes('f0_disagreement')) {
        const estimates = event.estimate_order.map(method => event[method+'_f0_hz']);
        // Anonymous candidate numbers are necessary to compare A/B; identities remain blind.
        el('comparison').textContent = `Estimate A: ${estimates[0]} Hz | Estimate B: ${estimates[1]} Hz`;
        if (visible) el('comparison').textContent += ` | A = ${event.estimate_order[0]}, B = ${event.estimate_order[1]}`;
      } else if (event.categories.includes('continuous_only_f0') && !visible) {
        el('comparison').textContent = 'Judge voiced speech first. If you cannot assess a hidden pitch value, choose cannot judge; diagnostic mode is available.';
      }
      el('reveal').disabled = !annotations[event.event_id]?.submitted;
    };
    const readAnswers = () => Object.fromEntries(Object.entries(controls).filter(([,control])=>control.value).map(([key,control])=>[key,control.value]));
    const draft = () => {
      const event = current();
      if (revealed) shownBefore[event.event_id] = true;
      annotations[event.event_id] = humanAnnotation(event,readAnswers(),el('note').value,dataset,el('review-mode').value,Boolean(shownBefore[event.event_id]),false);
      el('annotation-status').textContent = 'Draft autosaved. Submit when all applicable questions are answered.';
      displayAnswers(); progress(); persist();
    };
    const show = () => {
      const event = current(); revealed = false; controls = {};
      audio.pause(); audio.src = new URL(event.clip.audio_path,packageURL).href;
      el('review').hidden = false; el('event').value = event.event_id;
      el('event-title').textContent = event.word;
      el('event-context').textContent = `Source ${event.start.toFixed(2)}-${event.end.toFixed(2)} s`;
      el('target-context').replaceChildren();
      const before = document.createElement('span'); before.textContent = (event.previous_word?.text || '(start)') + (event.categories.includes('new_pause') ? ' [GAP] ' : ' ');
      const target = document.createElement('strong'); target.textContent = event.word;
      const after = document.createElement('span'); after.textContent = ' ' + (event.next_word?.text || '(end)');
      el('target-context').append(before,target,after);
      el('clip-context').textContent = `Native audio excerpt ${event.clip.source_start.toFixed(2)}-${event.clip.source_end.toFixed(2)} s; target ${event.clip.event_offset_seconds.toFixed(2)} s into clip. No audio processing.`;
      el('human-questions').replaceChildren();
      for (const [key,options] of Object.entries(humanQuestions(event,dataset))) {
        const label = document.createElement('label'); label.textContent = HUMAN_QUESTION_TEXT[key]; label.htmlFor = 'human-'+key;
        const select = document.createElement('select'); select.id = 'human-'+key;
        const empty = document.createElement('option'); empty.value = ''; empty.textContent = 'Choose a judgment'; select.append(empty);
        for (const value of options) { const option = document.createElement('option'); option.value = value; option.textContent = HUMAN_OPTION_LABELS[value] || value.replaceAll('_',' '); select.append(option); }
        select.value = annotations[event.event_id]?.judgments[key] || ''; select.addEventListener('change',draft);
        controls[key] = select; el('human-questions').append(label,select);
      }
      el('note').value = annotations[event.event_id]?.note || '';
      el('annotation-status').textContent = annotations[event.event_id]?.submitted ? 'Submitted judgments loaded.' : 'Not submitted; drafts autosave.';
      el('previous').disabled = index === 0; el('next').disabled = index === dataset.events.length-1;
      displayAnswers(); progress(); persist();
    };
    for (const event of dataset.events) {
      const option = document.createElement('option'); option.value = event.event_id;
      option.textContent = `${dataset.events.indexOf(event)+1}. ${event.word} (${event.start.toFixed(2)} s)`;
      el('event').append(option);
    }
    el('event').addEventListener('change',()=>{ index=dataset.events.findIndex(e=>e.event_id===el('event').value);show(); });
    const move = step => { if (dataset.events[index+step]) { index += step; show(); } };
    el('previous').addEventListener('click',()=>move(-1)); el('next').addEventListener('click',()=>move(1));
    el('note').addEventListener('input',draft);
    el('review-mode').addEventListener('change',()=>{revealed=false;displayAnswers();persist();});
    el('reveal').addEventListener('click',()=>{if(annotations[current().event_id]?.submitted){revealed=true;displayAnswers();}});
    el('save-judgment').addEventListener('click',()=>{
      try {
        const event = current(); annotations[event.event_id] = humanAnnotation(event,readAnswers(),el('note').value,dataset,el('review-mode').value,Boolean(shownBefore[event.event_id]));
        el('annotation-status').textContent = 'Judgments submitted and autosaved locally.';displayAnswers();progress();persist();
      } catch(error) { el('annotation-status').textContent = error.message; }
    });
    el('export').addEventListener('click',()=>{
      const blob = new Blob([JSON.stringify(humanExport(annotations,dataset),null,2)+'\n'],{type:'application/json'});
      const url = URL.createObjectURL(blob), link = document.createElement('a');
      link.href=url;link.download='milestone_5_7_annotations.json';link.click();URL.revokeObjectURL(url);
    });
    document.addEventListener('keydown',event=>{
      if (['INPUT','SELECT','TEXTAREA','BUTTON'].includes(event.target?.tagName)) return;
      if (event.code==='Space') {event.preventDefault();if(audio.paused)audio.play().catch(()=>{});else audio.pause();}
      if (event.key==='ArrowLeft') {event.preventDefault();move(-1);}
      if (event.key==='ArrowRight') {event.preventDefault();move(1);}
      if (/^[1-9]$/.test(event.key)) {
        const control = Object.values(controls).find(c=>!c.value);
        if (control?.options[Number(event.key)]) {control.value=control.options[Number(event.key)].value;draft();}
      }
    });
    show();status.textContent = `Ready: ${dataset.events.length} unique researcher review events. Human judgments required.`;
  } catch(error) { status.textContent = error.message; }
}
if (typeof module !== 'undefined') module.exports = {humanQuestions,completeHumanJudgments,humanAnnotation,humanExport,initializeHumanReview};
