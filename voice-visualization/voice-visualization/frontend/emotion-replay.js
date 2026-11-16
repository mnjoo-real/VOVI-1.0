/* Separate indicator; canonical caption spans remain identical to Ahn. */
function renderEmotionEmoji(currentTime,timeline) {
  const base=typeof module !== 'undefined' ? require('./app.js') : {renderAhn};
  return base.renderAhn(currentTime,timeline);
}
function replayEmotionIndicator(currentTime,timeline) {
  const api=typeof module !== 'undefined' ? require('./emotion.js') : {defaultEmotionIndicator,nextEmotionIndicator};
  let item=api.defaultEmotionIndicator();
  if (currentTime<=0) return item;
  for (const segment of [...timeline.segments].sort((a,b)=>a.start-b.start)) {
    if (segment.start>currentTime) break;
    item=api.nextEmotionIndicator(item,timeline.metadata?.emotion?.segments?.[segment.id]);
  }
  return item;
}
async function initializeEmotionOverlay() {
  const condition=document.getElementById('condition'),caption=document.getElementById('caption'),audio=document.getElementById('audio');
  const indicator=document.getElementById('emotion-indicator');
  let timeline={segments:[]};
  const update=()=>paintEmotionIndicator(indicator,replayEmotionIndicator(audio.currentTime,timeline),caption,
    condition.selectedOptions[0]?.dataset.emotion === 'emoji');
  condition.addEventListener('change',update);
  for (const event of ['timeupdate','seeked','seeking','ended']) audio.addEventListener(event,update);
  new MutationObserver(update).observe(caption,{childList:true,subtree:true,attributes:true,attributeFilter:['hidden']});
  update();
  const query=new URL(location.href).searchParams;
  const url=new URL(query.get('timeline') || '../data/samples/sample_timeline.json',location.href);
  try {
    const response=await fetch(url);
    if (response.ok) timeline=await response.json();
    update();
  } catch { /* Replay loader reports failures; neutral remains the default UI. */ }
}
if (typeof document !== 'undefined') initializeEmotionOverlay();
if (typeof module !== 'undefined') module.exports={renderEmotionEmoji,replayEmotionIndicator};
