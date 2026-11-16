/* Render state is derived solely from the current media timestamp. */
function activeSegment(currentTime, timeline) {
  return timeline.segments.find(segment => currentTime >= segment.start && currentTime < segment.end);
}

function renderOnlySTT(currentTime, timeline) {
  const segment = activeSegment(currentTime, timeline);
  return segment ? [{ text: segment.text, color: "#FFFFFF", font_weight: 500 }] : [];
}

function renderAhn(currentTime, timeline) {
  const segment = activeSegment(currentTime, timeline);
  if (!segment) return [];
  const mappingEnabled = timeline.metadata?.visual_mapping_enabled !== false;
  const mapped = Boolean(timeline.metadata?.visual_mapping);
  const spans = [];
  for (const word of segment.words) {
    if (currentTime < word.start) continue;
    const separator = word.separator ?? (spans.length ? " " : "");
    if (separator) spans.push({ text: separator });
    const wordVisual = mappingEnabled ? word.visual : { color: "#FFFFFF", font_weight: 500 };
    const pause = mapped ? word.visual?.pause_before_marker : (word.style?.pause_before ? "…" : null);
    if (mappingEnabled && pause) spans.push({ text: pause + " ", ...wordVisual, ...(mapped ? { kind: "pause-marker", word_id: word.id } : {}) });
    // Milestone 6 alignment units are data only; legacy authored visual units remain supported.
    const units = word.units?.length && !word.units.some(unit => unit.unit_type) ? word.units : [word];
    for (const unit of units) {
      const visual = mappingEnabled ? { ...wordVisual, ...unit.visual } : wordVisual;
      spans.push({ ...visual, text: unit.text, ...(mapped ? { kind: "word-text", word_id: word.id } : {}) });
      const extension = mapped ? unit.visual?.extension_marker : (unit.style?.extension ? "~" : null);
      if (mappingEnabled && unit !== word && extension) spans.push({ ...visual, text: extension, ...(mapped ? { kind: "extension-marker", word_id: word.id } : {}) });
    }
    if (mapped) {
      // All automatic marker strings/order come from backend mapping metadata.
      for (const label of timeline.metadata.visual_mapping.punctuation.suffix_order) {
        let marker = word.visual?.[label + "_marker"];
        if (label === "emphasis") marker ??= units.find(unit => unit.visual?.emphasis_marker)?.visual.emphasis_marker;
        if (mappingEnabled && marker) spans.push({ ...wordVisual, text: marker, kind: label + "-marker", word_id: word.id });
      }
    } else {
      // Legacy Milestone 1 manually authored flags retain their accepted behavior.
      if (mappingEnabled && word.style?.extension) spans.push({ ...wordVisual, text: "~" });
      if (mappingEnabled && (word.style?.emphasis || units.some(unit => unit.style?.emphasis))) {
        spans.push({ ...wordVisual, text: "!" });
      }
    }
  }
  return spans;
}

async function initialize() {
  const audio = document.getElementById("audio");
  const caption = document.getElementById("caption");
  const condition = document.getElementById("condition");
  const status = document.getElementById("status");
  const restart = document.getElementById("restart");
  const debug = document.getElementById("debug");
  let frame = null;
  let lastState = "";
  try {
    const query = new URL(location.href).searchParams;
    const debugMode = query.get("debug") === "1";
    const debugPanel = document.getElementById("debug-panel");
    if (debugPanel) debugPanel.hidden = !debugMode;
    const requestedTimeline = query.get("timeline");
    const timelineURL = new URL(requestedTimeline || "../data/samples/sample_timeline.json", location.href);
    const response = await fetch(timelineURL);
    if (response.status === 404) {
      throw new Error(`Timeline JSON not found at ${timelineURL.pathname}. Run the preprocessing command in README section 30 first`);
    }
    if (!response.ok) throw new Error(`Timeline request failed: ${response.status}`);
    const timeline = await response.json();
    if (timeline.version !== "0.1" || !Array.isArray(timeline.segments) || !timeline.audio?.src) {
      throw new Error("Unsupported or malformed timeline");
    }
    audio.src = new URL(timeline.audio.src, timelineURL).href;
    const render = () => {
      const time = audio.currentTime;
      const spans = condition.value === "ahn" ? renderAhn(time, timeline) : renderOnlySTT(time, timeline);
      const state = JSON.stringify(spans);
      if (state !== lastState) {
        const lines = document.createElement("div");
        lines.className = "lines";
        for (const item of spans) {
          const span = document.createElement("span");
          span.textContent = item.text;
          if (item.kind) span.className = item.kind;
          if (item.color) span.style.color = item.color;
          if (item.font_weight) span.style.fontWeight = item.font_weight;
          lines.append(span);
        }
        caption.replaceChildren(lines);
        caption.hidden = spans.length === 0;
        lastState = state;
      }
      if (debugMode) {
        const segment = activeSegment(time, timeline);
        const word = segment?.words.filter(word => word.start <= time).at(-1);
        debug.textContent = JSON.stringify({time: Number(time.toFixed(2)), condition: condition.value,
          segment: segment?.id ?? null, word: word?.text ?? null, acoustic: word?.acoustic ?? null,
          duration: word?.duration ?? null, gap: word?.pause_before ?? null,
          style: word?.style ?? null, visual: word?.visual ?? null}, null, 2);
      }
    };
    const tick = () => {
      render();
      frame = audio.paused || audio.ended ? null : requestAnimationFrame(tick);
    };
    audio.addEventListener("pause", () => {
      if (frame !== null) cancelAnimationFrame(frame);
      frame = null;
    });
    audio.addEventListener("play", () => { if (frame === null) tick(); });
    for (const event of ["pause", "seeking", "seeked", "timeupdate", "loadedmetadata", "ended"]) {
      audio.addEventListener(event, render);
    }
    audio.addEventListener("error", () => { status.textContent = "Audio could not be loaded. Check audio.src in the timeline and serve the repository root."; });
    condition.addEventListener("change", render);
    restart.addEventListener("click", () => { audio.currentTime = 0; render(); });
    restart.disabled = false;
    status.textContent = timeline.metadata?.stt_engine
      ? `Ready. STT timeline loaded (${timeline.metadata.language}). ${timeline.metadata.warnings?.length ?? 0} preprocessing warning(s); inspect JSON metadata.`
      : "Ready. The WAV is a synthetic timing placeholder; captions are manually authored.";
    render();
  } catch (error) {
    status.textContent = `Unable to load prototype: ${error.message}. See README for local launch and preprocessing instructions.`;
  }
}

if (typeof document !== "undefined") initialize();
if (typeof module !== "undefined") module.exports = { activeSegment, renderOnlySTT, renderAhn };
