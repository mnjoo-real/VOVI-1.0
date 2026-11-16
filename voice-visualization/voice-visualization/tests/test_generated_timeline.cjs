const { test } = require('node:test');
const assert = require('node:assert/strict');
const { execFileSync } = require('node:child_process');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const { renderOnlySTT, renderAhn } = require('../frontend/app.js');

// Use the actual Python conversion and schema, without loading a model or creating research artifacts.
const script = String.raw`
import json
from dataclasses import asdict
from backend.asr import ASRResult, ASRSegment, ASRWord, STTConfig
from backend.preprocess import build_timeline
from backend.schemas import Timeline
text = "\uc548\ub155,\uc138\uc0c1!"
result = ASRResult("ko", .99, 5, [ASRSegment(text, .5, 3, [
    ASRWord(text[:3], .5, 1.5), ASRWord(text[3:], 2, 2.8)
])])
data = asdict(build_timeline(result, "../audio/korean.wav", STTConfig(), "korean.wav"))
Timeline.from_dict(data)
print(json.dumps(data, ensure_ascii=False, allow_nan=False))
`;
const timeline = JSON.parse(execFileSync(process.env.PYTHON || 'python', ['-c', script], {
  cwd: path.join(__dirname, '..'), encoding: 'utf8',
  env: { ...process.env, PYTHONIOENCODING: 'utf-8' },
}));
const text = spans => spans.map(span => span.text).join('');

test('Milestone 4 semantic labels are gated while legacy manual visualization remains available', () => {
  const detected = structuredClone(timeline);
  detected.metadata.visual_mapping_enabled = false;
  for (const word of detected.segments[0].words) {
    word.style = { emphasis: true, extension: true, pause_before: true };
    word.visual = { color: '#D35634', font_weight: 900 };
  }
  for (const time of [.5, 1, 2.5, .5, 3]) {
    assert.deepEqual(renderOnlySTT(time, detected), renderOnlySTT(time, timeline));
    assert.deepEqual(renderAhn(time, detected), renderAhn(time, timeline));
  }
  detected.metadata.visual_mapping_enabled = true;
  assert.ok(text(renderAhn(2.5, detected)).includes('~'));
});

test('acoustic metadata and descriptive statistics never change rendering', () => {
  const enriched = structuredClone(timeline);
  enriched.normalization = {
    pitch: { min: 100, median: 200, max: 440, valid_count: 2 },
    volume: { min: .01, median: .5, max: .9, valid_count: 2 },
  };
  for (const word of enriched.segments[0].words) {
    word.acoustic = { rms: .9, f0_hz: 440, voiced_fraction: 1, frame_count: 10, voiced_frame_count: 10, status: 'voiced' };
    word.duration = word.end - word.start;
  }
  for (const time of [0, .5, 1, 2.5, .5, 3, 5]) {
    assert.deepEqual(renderOnlySTT(time, enriched), renderOnlySTT(time, timeline));
    assert.deepEqual(renderAhn(time, enriched), renderAhn(time, timeline));
  }
});

test('Python-generated data preserves ASR punctuation and neutral word-timed paint-on', () => {
  const segment = timeline.segments[0];
  assert.equal(text(renderOnlySTT(.5, timeline)), segment.text);
  assert.equal(text(renderAhn(.5, timeline)), segment.words[0].text);
  assert.equal(text(renderAhn(2.5, timeline)), segment.text);
  assert.equal(text(renderAhn(.5, timeline)), segment.words[0].text);
  for (const span of renderAhn(2.5, timeline)) {
    assert.equal(span.color, '#FFFFFF');
    assert.equal(span.font_weight, 500);
  }
  assert.deepEqual(renderAhn(3, timeline), []);
  assert.equal(timeline.normalization.pitch, null);
  assert.equal(timeline.normalization.volume, null);
});

test('page loads selected generated JSON and matching audio; switching preserves playback', async () => {
  const elements = {};
  function element() {
    return {
      hidden: true, disabled: true, value: 'stt', currentTime: 0, paused: true, ended: false,
      style: {}, children: [], events: {},
      append(child) { this.children.push(child); },
      replaceChildren(child) { this.children = [child]; },
      addEventListener(name, fn) { (this.events[name] ??= []).push(fn); },
      fire(name) { for (const fn of this.events[name] ?? []) fn(); },
    };
  }
  for (const id of ['audio', 'caption', 'condition', 'status', 'restart', 'debug']) elements[id] = element();
  let requested;
  let frameCallback;
  const context = {
    document: { getElementById: id => elements[id], createElement: element },
    location: { href: 'http://localhost:8000/frontend/?timeline=../data/processed/sample_timeline.json' },
    URL,
    fetch: async url => { requested = url.href; return { ok: true, json: async () => timeline }; },
    requestAnimationFrame: fn => { frameCallback = fn; return 1; },
    cancelAnimationFrame: () => { frameCallback = null; },
  };
  vm.runInNewContext(fs.readFileSync(path.join(__dirname, '../frontend/app.js'), 'utf8'), context);
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(requested, 'http://localhost:8000/data/processed/sample_timeline.json');
  const { audio, caption, condition, status, restart } = elements;
  assert.equal(audio.src, 'http://localhost:8000/data/audio/korean.wav');
  assert.match(status.textContent, /STT timeline loaded \(ko\)/);
  const visible = () => caption.children[0].children.map(span => span.textContent).join('');
  audio.currentTime = .5;
  audio.fire('seeked');
  assert.equal(visible(), timeline.segments[0].text);
  audio.paused = false;
  audio.fire('play');
  const source = audio.src;
  condition.value = 'ahn';
  condition.fire('change');
  assert.equal(audio.currentTime, .5);
  assert.equal(audio.paused, false);
  assert.equal(audio.src, source);
  assert.equal(visible(), timeline.segments[0].words[0].text);
  audio.currentTime = 2.5;
  frameCallback();
  assert.equal(visible(), timeline.segments[0].text);
  audio.currentTime = .5;
  audio.fire('seeking');
  assert.equal(visible(), timeline.segments[0].words[0].text);
  audio.paused = true;
  audio.fire('pause');
  assert.equal(frameCallback, null);
  audio.paused = false;
  audio.fire('play');
  assert.equal(typeof frameCallback, 'function');
  restart.fire('click');
  assert.equal(audio.currentTime, 0);
  assert.equal(caption.hidden, true);
});
