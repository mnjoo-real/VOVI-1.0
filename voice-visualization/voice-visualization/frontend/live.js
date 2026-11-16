const ui = Object.fromEntries(['start','stop','condition','export','status','caption','preview','history','metrics','emotion-enabled','emotion-status'].map(id => [id, document.getElementById(id)]));
let run = null, current = null, shownAt = 0, presentation = [], records = [], lastRender = '';
let displayTimer = null;
let recordingMetadata = null;
let displayedEmotion=defaultEmotionIndicator();
const emotionIndicator=document.getElementById('emotion-indicator');
const MAX_RECORDS = 500, MAX_QUEUE_SECONDS = 12;

async function api(path, state, pcm) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 120000);
  try {
    const response = await fetch('/api/live/' + path, {method:'POST', signal:controller.signal,
      headers: state ? {'Content-Type':'application/octet-stream', 'X-Live-Session':state.token, 'X-Live-Sequence':String(state.sequence)} : {},
      body:pcm});
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
    return data;
  } finally { clearTimeout(timer); }
}

function accept(data, state) {
  state.sequence = data.next_sequence;
  for (const event of data.events) {
    if (event.final) {
      ui.preview.textContent = '';
      if (!event.text) continue;
      event.received_at = new Date().toISOString();
      records.push(event);
      if (records.length > MAX_RECORDS) records.shift();
      presentation.push(event);
      if (presentation.length > 20) throw new Error('자막 표시가 처리 속도를 따라가지 못했습니다. 종료 후 다시 시작해 주세요.');
      const line = document.createElement('p'); line.textContent = event.text;
      ui.history.append(line);
      if (ui.history.children.length > MAX_RECORDS) ui.history.firstChild.remove();
      ui.export.disabled = false;
      const warnings = event.warnings.length ? ' · 음절 정렬 일부를 단어 단위로 표시' : '';
      ui.status.textContent = `자막 확정${event.statistics?.warmup ? ' · 음성 통계 수집 중' : ''}${warnings}`;
    } else ui.preview.textContent = event.text ? `인식 중: ${event.text}` : '';
  }
  ui.metrics.textContent = JSON.stringify({capture_seconds:state.captured/16000,
    queued_seconds:state.queued/16000, server:data.metrics,
    latest_event:data.events.at(-1)?.metrics, statistics:data.events.at(-1)?.statistics, emotion:data.events.at(-1)?.emotion}, null, 2);
}

async function drain(state) {
  if (state.draining || state.failed) return;
  state.draining = true;
  try {
    while (state.queue.length && !state.failed) {
      const chunk = state.queue.shift(); state.queued -= chunk.length;
      const data = await api('chunk', state, chunk);
      if (!state.failed) accept(data, state);
    }
    if (!state.failed && state.stopping && state.flushed && !state.finished) {
      state.finished = true;
      accept(await api('finish', state, new Float32Array()), state);
      ui.status.textContent = '마이크 종료 · 남은 자막 표시 중';
      if (run === state) run = null;
      ui.start.disabled = false; ui.stop.disabled = true;
      ui['emotion-enabled'].disabled = false;
    }
  } catch (error) { await fail(state, error); }
  finally { state.draining = false; }
}

function enqueue(state, data, flush = false) {
  for (const value of data) state.pending.push(value);
  state.captured += data.length;
  const size = state.chunkSize;
  while (state.pending.length >= size || (flush && state.pending.length)) {
    const chunk = Float32Array.from(state.pending.splice(0, size));
    state.queue.push(chunk); state.queued += chunk.length;
  }
  if (state.queued/16000 > MAX_QUEUE_SECONDS) {
    void fail(state, new Error('처리가 음성 입력보다 느려 대기 한도를 넘었습니다. 녹음을 종료했습니다. 모델 또는 장치 설정을 조정해 주세요.'));
    return;
  }
  void drain(state);
}

async function release(state) {
  state.stream?.getTracks().forEach(track => track.stop());
  state.source?.disconnect(); state.node?.disconnect();
  if (state.context && state.context.state !== 'closed') await state.context.close();
}

async function fail(state, error) {
  if (state.failed) return;
  state.failed = true;
  state.queue = []; state.pending = []; state.queued = 0;
  await release(state);
  // A failed inference request may still be running. Try abort again after busy.
  for (let attempt = 0; state.token && attempt < 3; attempt++) {
    try { await api('abort', state); break; }
    catch { await new Promise(resolve => setTimeout(resolve, 500)); }
  }
  if (run === state) run = null;
  ui.status.textContent = `오류: ${error.message}`;
  ui.preview.textContent = ''; ui.start.disabled = false; ui.stop.disabled = true;
  ui['emotion-enabled'].disabled = false;
}

ui.start.onclick = async () => {
  displayedEmotion=defaultEmotionIndicator();
  current=null; presentation=[]; paint();
  ui.start.disabled = true; ui.status.textContent = '마이크와 음성 모델 준비 중…';
  ui['emotion-enabled'].disabled = true;
  const state = {sequence:0, queue:[], queued:0, captured:0, pending:[], stopping:false, flushed:false};
  run = state;
  try {
    // Request permission before allocating a server session. Record only after models load.
    state.stream = await navigator.mediaDevices.getUserMedia({audio:{channelCount:1,
      echoCancellation:false, noiseSuppression:false, autoGainControl:false}});
    const setup = await api('start',null,JSON.stringify({emotion:ui['emotion-enabled'].checked})); state.token = setup.session;
    ui['emotion-status'].textContent = setup.emotion_available ? '음성·자막 감정 분석 준비 완료 · 확정 발화에 적용합니다.'
      : ui['emotion-enabled'].checked ? '감정 모델을 준비할 수 없습니다. 처리 상태에서 이유를 확인하세요.' : '감정 분석이 꺼져 있습니다.';
    if (setup.emotion_warning) ui.metrics.textContent = setup.emotion_warning;
    records = []; presentation = []; current = null; lastRender = '';
    ui.history.replaceChildren(); ui.export.disabled = true;
    state.chunkSize = Math.round(setup.chunk_seconds * setup.sample_rate);
    state.context = new AudioContext(); await state.context.resume();
    recordingMetadata = {config:setup.config, stt:setup.stt, alignment_available:setup.alignment_available,
      capture_sample_rate:state.context.sampleRate, analysis_sample_rate:setup.sample_rate,
      emotion:setup.emotion_metadata, emotion_warning:setup.emotion_warning, started_at:new Date().toISOString()};
    const resampler = new PCMResampler(state.context.sampleRate, setup.sample_rate);
    await state.context.audioWorklet.addModule('pcm-worklet.js');
    state.node = new AudioWorkletNode(state.context, 'vovi-pcm');
    state.source = state.context.createMediaStreamSource(state.stream);
    state.node.port.onmessage = async ({data}) => {
      if (state.failed) return;
      if (data.flushed) {
        enqueue(state, [], true); state.flushed = true;
        await release(state); void drain(state);
      } else enqueue(state, resampler.push(data));
    };
    state.source.connect(state.node); state.node.connect(state.context.destination);
    ui.stop.disabled = false;
    ui.status.textContent = setup.alignment_available ? '듣고 있습니다' : '듣고 있습니다 · 음절 모델을 사용할 수 없어 단어 단위로 표시합니다';
  } catch (error) { await fail(state, error); }
};

ui.stop.onclick = () => {
  if (!run || run.stopping) return;
  run.stopping = true; ui.stop.disabled = true;
  ui.status.textContent = '남은 음성을 처리하고 있습니다…';
  run.node.port.postMessage('flush');
};

function paint() {
  const now = performance.now();
  if (current) {
    const first = current.words[0]?.start ?? current.start;
    const duration = Math.max(0, (current.words.at(-1)?.end ?? current.end)-first);
    if (now-shownAt > (duration+1.5)*1000) current = null;
  }
  if (!current && presentation.length) { current = presentation.shift(); shownAt = now; }
  const emotion = current?.emotion;
  if (ui.condition.value !== 'ahn_emoji') {
    ui['emotion-status'].hidden = true;
  } else {
    ui['emotion-status'].hidden = false;
    if (emotion) ui['emotion-status'].textContent = emotion.status === 'accepted'
      ? `추정 감정: ${{happy:'기쁨',happiness:'기쁨',sad:'슬픔',sadness:'슬픔',angry:'화남',neutral:'중립',fear:'두려움',surprise:'놀람',disgust:'불쾌감'}[emotion.label] || emotion.label}`
      : emotion.status === 'uncertain' ? '감정 변화가 확정되지 않아 이전 이모지를 유지합니다.' : '감정 분석을 사용할 수 없어 기존 표시를 유지합니다.';
    else if (!current) ui['emotion-status'].textContent = run?.stopping ? '남은 자막을 처리 중입니다.' : '감정 분석을 켜고 시작하면 확정 발화에 이모지를 표시합니다.';
  }
  const spans = liveSpans(current, ui.condition.value, (now-shownAt)/1000);
  const serialized = JSON.stringify(spans);
  if (serialized !== lastRender) {
    const lines = document.createElement('div'); lines.className = 'lines';
    for (const item of spans) {
      const span = document.createElement('span'); span.textContent = item.text;
      if (item.kind) span.className = item.kind;
      if (item.aria_label) { span.setAttribute('aria-label',item.aria_label); span.setAttribute('role','img'); }
      span.style.color = item.color || '#FFFFFF'; span.style.fontWeight = item.font_weight || 500;
      lines.append(span);
    }
    ui.caption.replaceChildren(lines); ui.caption.hidden = !spans.length; lastRender = serialized;
  }
  if (current?.final) displayedEmotion=nextEmotionIndicator(displayedEmotion,emotion);
  paintEmotionIndicator(emotionIndicator,displayedEmotion,ui.caption,ui.condition.value === 'ahn_emoji');
}
displayTimer = setInterval(paint, 30);
ui.condition.onchange = () => {
  if (!run && ui.condition.value === 'ahn_emoji') ui['emotion-enabled'].checked = true;
  paint();
};
ui.export.onclick = () => {
  const blob = new Blob([JSON.stringify({version:'live-v1', paper:'Ahn et al. 2025, sections 3.1–3.2',
    policy:'causal session normalization; delayed word paint-on; provisional thresholds', metadata:recordingMetadata, events:records}, null, 2)], {type:'application/json'});
  const url = URL.createObjectURL(blob), link = document.createElement('a');
  link.href = url; link.download = 'vovi-live-session.json'; link.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
};
window.addEventListener('pagehide', () => {
  if (run) {
    run.stream?.getTracks().forEach(track => track.stop());
    if (run.token) fetch('/api/live/abort', {method:'POST', headers:{'X-Live-Session':run.token}, keepalive:true}).catch(() => {});
  }
  clearInterval(displayTimer);
});
