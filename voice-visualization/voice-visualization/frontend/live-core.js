/* Sample-clock resampling and pure delayed word paint-on. Browser + Node tests. */
class PCMResampler {
  constructor(rate, target = 16000) {
    this.rate = rate; this.target = target;
    this.total = 0; this.output = 0; this.area = 0; this.weight = 0;
  }
  push(input) {
    const result = [];
    // Area averaging over output bins: preserves phase across worklet messages,
    // attenuates high frequencies when downsampling, never drops message tails.
    const width = this.rate / this.target;
    for (const sample of input) {
      let left = this.total, right = ++this.total;
      while (left < right) {
        const edge = (this.output + 1) * width;
        const end = Math.min(right, edge);
        this.area += sample * (end - left);
        this.weight += end - left;
        left = end;
        if (left >= edge - 1e-9) {
          result.push(this.area / this.weight);
          this.output++; this.area = this.weight = 0;
        }
      }
    }
    return Float32Array.from(result);
  }
}

function liveSpans(event, condition, elapsed) {
  if (!event) return [];
  if (!event.final) return [{text: event.text, color: '#FFFFFF', font_weight: 500}];
  const spans = [];
  const first = event.words[0]?.start ?? event.start;
  // Caption pages stay within roughly two 29-character lines. Keep word timing
  // within the original utterance rather than restarting the clock per page.
  const pages = []; let page = [], count = 0;
  for (const word of event.words) {
    if (page.length && count + word.text.length + 1 > 50) { pages.push(page); page = []; count = 0; }
    page.push(word); count += word.text.length + 1;
  }
  if (page.length) pages.push(page);
  const selected = pages.filter(p => p[0].start - first <= elapsed + 1e-6).at(-1) ?? pages[0] ?? [];
  if (condition === 'stt') return [{text:selected.map((w,i) => (i ? w.separator ?? ' ' : '') + w.text).join(''), color:'#FFFFFF', font_weight:500}];
  for (const word of selected) {
    if (word.start - first > elapsed + 1e-6) break;
    // Paper: ellipsis before the inter-word space, then next word.
    if (word.pause) spans.push({text: '…', color: '#FFFFFF', font_weight: 500});
    if (spans.length && word.separator !== '') spans.push({text: word.separator ?? ' '});
    const units = word.display_units?.length ? word.display_units : [{text: word.text}];
    for (const unit of units) {
      spans.push({...unit, text: unit.text});
      if (unit.extension) spans.push({...unit, text: '~'});
    }
    if (word.emphasis) spans.push({...units.at(-1), text: '!'});
  }
  return spans;
}
if (typeof module !== 'undefined') module.exports = {PCMResampler, liveSpans};
