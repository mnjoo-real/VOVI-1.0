/* Developer-only review. No production thresholds, labels, or mapping are written. */
const JUDGMENTS = {
  extension: [['clearly_elongated', 'Clearly elongated'], ['possibly_elongated', 'Possibly elongated'], ['not_elongated', 'Not elongated'], ['unsure', 'Unsure']],
  emphasis: [['clearly_emphasized', 'Clearly emphasized'], ['possibly_emphasized', 'Possibly emphasized'], ['not_emphasized', 'Not emphasized'], ['unsure', 'Unsure']],
  pause: [['meaningful_pause', 'Meaningful pause'], ['ordinary_spacing', 'Ordinary spacing'], ['not_perceptible', 'Not perceptible'], ['unsure', 'Unsure']],
  f0: [['pitch_plausible', 'Pitch perceptually plausible'], ['pitch_implausible', 'Pitch seems implausible'], ['cannot_judge', 'Cannot judge']],
  volume: [['relative_loudness_plausible', 'Mapped relative loudness seems plausible'], ['questionable', 'Questionable'], ['cannot_judge', 'Cannot judge']],
};
const CATEGORY_ORDER = ['new_pauses', 'f0_comparison', 'rms_top', 'emphasis', 'extension', 'pause', 'f0', 'rms', 'near_threshold', 'visual'];

function comparisonRows(event) {
  const pitch = event.f0_comparison, pause = event.pause_comparison;
  if (pitch) return [['Measurement', 'Legacy isolated', 'Continuous'],
    ['F0 Hz', pitch.legacy.f0_hz, pitch.continuous.f0_hz],
    ['Voiced fraction', pitch.legacy.voiced_fraction, pitch.continuous.voiced_fraction],
    ['Reliable voiced frames', pitch.legacy.voiced_frame_count, pitch.continuous.voiced_frame_count],
    ['Total frames', pitch.legacy.frame_count, pitch.continuous.frame_count],
    ['Absolute difference Hz', pitch.absolute_difference_hz, ''],
    ['Relative difference % (legacy denominator)', pitch.relative_difference_percent, '']];
  if (pause) return [['Measurement', 'Old segment-local', 'New global'],
    ['Gap seconds', pause.old_gap, pause.new_gap], ['Pause label', pause.old_label, pause.new_label],
    ['D_space seconds (unchanged)', pause.threshold_seconds, pause.threshold_seconds],
    ['Previous word', pause.previous_word?.text, pause.previous_word?.end],
    ['Following word', pause.next_word?.text, pause.next_word?.start],
    ['ASR segment boundary', pause.segment_boundary, ''], ['Eligible', pause.eligible, '']];
  return [];
}

function buildAnnotation(event, judgment, note, dataset, now = new Date().toISOString()) {
  if (!(JUDGMENTS[event.judgment_type] || []).some(([key]) => key === judgment)) throw new Error('Choose a valid listening judgment');
  return {
    event_id: event.event_id, canonical_word_id: event.canonical_word_id,
    category: event.category, subgroup: event.subgroup, word: event.word,
    source_start: event.start, source_end: event.end,
    detector_output: event.detector_output, relevant_acoustic_values: event.acoustic,
    duration: event.duration, gap_before: event.gap_before, derived: event.derived,
    visual: event.visual, thresholds: event.thresholds, diagnostic_gap: event.diagnostic_gap,
    f0_comparison: event.f0_comparison, pause_comparison: event.pause_comparison, rms_audit: event.rms_audit,
    clip: event.clip, manual_judgment: judgment, note: note || '', annotated_at: now,
    dataset_id: dataset.dataset_id, source_timeline_sha256: dataset.source_timeline_sha256,
  };
}

function annotationExport(annotations, dataset) {
  return {schema_version: 'validation_annotations_v1', scope: 'engineering_perceptual_sanity_review',
    dataset_id: dataset.dataset_id, source_timeline: dataset.source_timeline,
    source_timeline_sha256: dataset.source_timeline_sha256, source_audio: dataset.source_audio,
    annotations: Object.values(annotations).sort((a, b) => a.event_id.localeCompare(b.event_id))};
}

async function initializeValidation() {
  if (new URL(location.href).searchParams.get('review') === 'milestone_5_7r') {
    await initializeKoreanReview(); return;
  }
  if (new URL(location.href).searchParams.get('review') === 'milestone_5_7') {
    await initializeHumanReview(); return;
  }
  const element = id => document.getElementById(id);
  const status = element('validation-status'), category = element('category'), selector = element('event');
  const audio = element('event-audio'), frame = element('prototype-preview');
  let selected, visible = [], dataset, annotations = {}, storageKey, previewLoaded = false;
  try {
    const packageURL = new URL('../data/validation/validation_events.json', location.href);
    const response = await fetch(packageURL);
    if (!response.ok) throw new Error(`Validation package request failed (${response.status}); run scripts/analyze_validation.py first`);
    dataset = await response.json();
    if (!dataset.dataset_id || !Array.isArray(dataset.events) || new Set(dataset.events.map(e => e.event_id)).size !== dataset.events.length) throw new Error('Malformed validation package');
    storageKey = 'vovi-validation-' + dataset.dataset_id;
    try {
      const saved = JSON.parse(localStorage.getItem(storageKey) || '{}');
      if (saved.dataset_id === dataset.dataset_id && Array.isArray(saved.annotations)) {
        const ids = new Set(dataset.events.map(e => e.event_id));
        for (const a of saved.annotations) if (ids.has(a.event_id) && a.dataset_id === dataset.dataset_id) annotations[a.event_id] = a;
      }
    } catch { status.textContent = 'Cached judgments could not be read; export new judgments when finished.'; }
    for (const name of CATEGORY_ORDER) {
      const count = dataset.events.filter(e => e.category === name).length;
      if (!count) continue;
      const option = document.createElement('option'); option.value = name; option.textContent = `${name} (${count})`; category.append(option);
    }
    const progress = () => {
      element('progress').textContent = `${Object.keys(annotations).length} / ${dataset.events.length} review events saved. Nothing is sent to the server.`;
      element('export').disabled = Object.keys(annotations).length === 0;
    };
    const syncPreview = () => {
      if (!selected || !previewLoaded || !element('preview-panel').open) return;
      try {
        const doc = frame.contentDocument, inner = doc.getElementById('audio');
        if (!inner) return;
        inner.pause(); inner.controls = false;
        const restart = doc.getElementById('restart'); if (restart) restart.disabled = true;
        inner.currentTime = selected.clip.source_start + audio.currentTime;
        inner.dispatchEvent(new Event('timeupdate'));
      } catch { /* A still-loading preview never blocks annotation or event playback. */ }
    };
    const loadPreview = () => {
      if (!element('preview-panel').open) return;
      if (!frame.getAttribute('src')) {
        frame.src = new URL('index.html?timeline=../data/processed/' + encodeURIComponent(dataset.source_timeline), location.href).href;
      } else syncPreview();
    };
    frame.addEventListener('load', () => {
      previewLoaded = true;
      const condition = frame.contentDocument?.getElementById('condition');
      if (condition) { condition.value = 'ahn'; condition.dispatchEvent(new Event('change')); }
      const inner = frame.contentDocument?.getElementById('audio');
      if (inner) {
        inner.controls = false; inner.pause();
        inner.addEventListener('loadedmetadata', syncPreview);
      }
      syncPreview();
    });
    element('preview-panel').addEventListener('toggle', loadPreview);
    for (const event of ['timeupdate', 'seeked', 'loadedmetadata', 'pause', 'play']) audio.addEventListener(event, syncPreview);
    const show = () => {
      selected = visible.find(e => e.event_id === selector.value);
      if (!selected) { element('review').hidden = true; return; }
      audio.pause(); audio.src = new URL(selected.clip.audio_path, packageURL).href;
      element('review').hidden = false;
      element('event-title').textContent = `${selected.word} — ${selected.subgroup}`;
      element('event-context').textContent = `${selected.event_id} | source ${selected.start.toFixed(2)}–${selected.end.toFixed(2)} s | ${selected.sampling_reason}`;
      const comparison = element('comparison');
      if (comparison) {
        comparison.replaceChildren();
        const rows = comparisonRows(selected);
        if (rows.length) {
          const table = document.createElement('table');
          rows.forEach((values, i) => {
            const row = document.createElement('tr');
            values.forEach(value => { const cell = document.createElement(i === 0 ? 'th' : 'td'); cell.textContent = value === null || value === undefined ? 'unavailable' : String(value); row.append(cell); });
            table.append(row);
          });
          comparison.append(table);
        }
      }
      element('clip-context').textContent = `Excerpt ${selected.clip.source_start.toFixed(2)}–${selected.clip.source_end.toFixed(2)} s; event begins ${selected.clip.event_offset_seconds.toFixed(2)} s into the clip. Original sample rate and channels retained.`;
      element('metrics').textContent = JSON.stringify({canonical_word_id: selected.canonical_word_id,
        acoustic: selected.acoustic, duration: selected.duration, gap_before: selected.gap_before,
        derived: selected.derived, current_detector_output: selected.detector_output,
        current_mapped_visual: selected.visual, thresholds: selected.thresholds,
        threshold_margins: selected.threshold_margins, diagnostic_gap: selected.diagnostic_gap,
        f0_comparison: selected.f0_comparison, pause_comparison: selected.pause_comparison, rms_audit: selected.rms_audit,
        sampling_reasons: selected.sampling_reasons}, null, 2);
      const judgment = element('judgment'); judgment.replaceChildren();
      const empty = document.createElement('option'); empty.value = ''; empty.textContent = 'Choose a judgment'; judgment.append(empty);
      for (const [key, text] of JUDGMENTS[selected.judgment_type]) {
        const option = document.createElement('option'); option.value = key; option.textContent = text; judgment.append(option);
      }
      const saved = annotations[selected.event_id]; judgment.value = saved?.manual_judgment || '';
      element('note').value = saved?.note || '';
      element('annotation-status').textContent = saved ? 'Saved judgment loaded.' : 'Not yet judged.';
      const index = visible.indexOf(selected); element('previous').disabled = index === 0; element('next').disabled = index === visible.length - 1;
      syncPreview();
    };
    const filter = () => {
      visible = dataset.events.filter(e => e.category === category.value);
      selector.replaceChildren();
      for (const [index, event] of visible.entries()) {
        const option = document.createElement('option'); option.value = event.event_id;
        option.textContent = `${index + 1}. ${event.word} (${event.start.toFixed(2)} s) — ${event.subgroup}`; selector.append(option);
      }
      selector.value = visible[0]?.event_id || ''; show();
    };
    category.addEventListener('change', filter); selector.addEventListener('change', show);
    for (const [id, step] of [['previous', -1], ['next', 1]]) element(id).addEventListener('click', () => {
      const index = visible.indexOf(selected) + step;
      if (visible[index]) { selector.value = visible[index].event_id; show(); }
    });
    element('save-judgment').addEventListener('click', () => {
      try {
        annotations[selected.event_id] = buildAnnotation(selected, element('judgment').value, element('note').value, dataset);
        try { localStorage.setItem(storageKey, JSON.stringify(annotationExport(annotations, dataset))); }
        catch { element('annotation-status').textContent = 'Saved in memory; browser storage unavailable. Export now.'; progress(); return; }
        element('annotation-status').textContent = 'Judgment saved locally.'; progress();
      } catch (error) { element('annotation-status').textContent = error.message; }
    });
    element('export').addEventListener('click', () => {
      const blob = new Blob([JSON.stringify(annotationExport(annotations, dataset), null, 2) + '\n'], {type: 'application/json'});
      const url = URL.createObjectURL(blob), link = document.createElement('a');
      link.href = url; link.download = 'validation_annotations.json'; link.click(); URL.revokeObjectURL(url);
    });
    audio.addEventListener('error', () => { status.textContent = 'Event audio failed to load; verify generated clips and launch scripts/serve.py.'; });
    category.value = CATEGORY_ORDER.find(name => dataset.events.some(e => e.category === name)) || '';
    filter(); progress(); status.textContent = `Ready: ${dataset.events.length} diagnostic events. No judgments are automatic.`;
  } catch (error) { status.textContent = error.message; }
}

if (typeof document !== 'undefined') initializeValidation();
if (typeof module !== 'undefined') module.exports = {JUDGMENTS, buildAnnotation, annotationExport, comparisonRows};
