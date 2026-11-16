/* Inspection only. Production renderers never consume these syllable timings. */
function exportAlignmentJudgments(review, judgments) {
  return {version: "milestone_6", dataset_id: review.dataset_id, judgments,
    manual_validation_completed: review.samples.every(s => Boolean(judgments[s.word_id]?.judgment))};
}
async function initializeAlignment() {
  const get = id => document.getElementById("alignment-" + id);
  const status = get("status"), audio = get("audio");
  try {
    const response = await fetch("../data/validation/milestone_6_inspection_set.json");
    if (!response.ok) throw Error("점검 자료를 불러올 수 없습니다: " + response.status);
    const review = await response.json();
    const key = "vovi-alignment-6-" + review.dataset_id;
    let saved;
    try { saved = JSON.parse(localStorage.getItem(key) || "{}"); } catch { saved = {}; }
    let position = 0, judgments = saved.judgments || {}, stopAt = null;
    audio.src = review.source_audio;
    audio.addEventListener("timeupdate", () => {
      if (stopAt !== null && audio.currentTime >= stopAt) { audio.pause(); stopAt = null; }
    });
    audio.addEventListener("ended", () => { stopAt = null; });
    // Media timeupdate can be ~250 ms apart, too coarse for syllable audition.
    function intervalTick() {
      if (stopAt !== null && audio.currentTime >= stopAt) { audio.pause(); stopAt = null; }
      if (!audio.paused) requestAnimationFrame(intervalTick);
    }
    audio.addEventListener("play", () => requestAnimationFrame(intervalTick));
    async function play(start, end) {
      if (!Number.isFinite(start) || !Number.isFinite(end) || end <= start) return;
      audio.pause(); audio.currentTime = start; stopAt = end;
      try { await audio.play(); } catch (error) { status.textContent = "재생 실패: " + error.message; }
    }
    function render() {
      audio.pause(); stopAt = null;
      const sample = review.samples[position];
      get("position").textContent = `${position + 1} / ${review.samples.length}`;
      get("word").textContent = sample.text;
      get("timing").textContent = `단어 ${sample.start.toFixed(3)}–${sample.end.toFixed(3)}초 · 주변 문맥 ${sample.context_start.toFixed(3)}–${sample.context_end.toFixed(3)}초 · ${sample.aligned_syllables}/${sample.expected_syllables} 음절 정렬`;
      get("limitations").textContent = sample.category === "mixed_words" ? "혼합 표기: 숫자·영문은 한국어 음절로 정렬하지 않습니다." : "";
      get("context").onclick = () => play(sample.context_start, sample.context_end);
      get("whole").onclick = () => play(sample.start, sample.end);
      const units = sample.units.map(unit => {
        const row = document.createElement("p");
        const text = document.createElement("span");
        text.textContent = unit.text + " · " + (unit.start === null ? (unit.alignable ? "정렬 실패" : "정렬 대상 아님") : `${unit.start.toFixed(3)}–${unit.end.toFixed(3)}초`);
        row.append(text);
        const button = document.createElement("button"); button.className = "alignment-syllable-play";
        button.textContent = "듣기"; button.disabled = unit.start === null;
        button.onclick = () => play(unit.start, unit.end); row.append(button); return row;
      });
      get("units").replaceChildren(...units);
      const options = review.options.map(option => {
        const label = document.createElement("label"), input = document.createElement("input");
        input.type = "radio"; input.name = "alignment-judgment"; input.value = option;
        input.checked = judgments[sample.word_id]?.judgment === option;
        label.append(input, document.createTextNode(option + " ")); return label;
      });
      get("options").replaceChildren(...options);
      get("note").value = judgments[sample.word_id]?.note || "";
      get("diagnostics").textContent = JSON.stringify({score_semantics: "CTC 경로의 목표 토큰 사후확률 평균입니다. 경계 정확도의 신뢰도는 아닙니다.", units: sample.units}, null, 2);
      get("prev").disabled = position === 0; get("next").disabled = position === review.samples.length - 1;
      status.textContent = `준비 완료: ${review.samples.length}개 단어 · 저장된 판단 ${Object.keys(judgments).length}개`;
    }
    get("prev").onclick = () => { if (position > 0) { position--; render(); } };
    get("next").onclick = () => { if (position < review.samples.length-1) { position++; render(); } };
    get("save").onclick = () => {
      const selected = document.querySelector('input[name="alignment-judgment"]:checked');
      if (!selected) { status.textContent = "판단을 선택해 주세요."; return; }
      judgments[review.samples[position].word_id] = {judgment: selected.value, note: get("note").value};
      try { localStorage.setItem(key, JSON.stringify({judgments})); status.textContent = "판단 저장됨"; }
      catch { status.textContent = "브라우저 저장 실패. 내보내기로 보관해 주세요."; }
    };
    get("export").onclick = () => {
      const data = exportAlignmentJudgments(review, judgments);
      const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], {type: "application/json"}));
      const link = document.createElement("a"); link.href = url; link.download = "milestone_6_alignment_judgments.json"; link.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    };
    render();
  } catch (error) { status.textContent = error.message; }
}
if (typeof document !== "undefined" && !['milestone_6_5','milestone_6_5r'].includes(new URLSearchParams(location.search).get('review'))) initializeAlignment();
if (typeof module !== "undefined") module.exports = {exportAlignmentJudgments};
