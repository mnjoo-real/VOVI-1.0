/* A separate semantic channel. Never changes canonical text, pitch or styles. */
function emotionEmojiSpan(emotion) {
  const catalog = typeof module !== 'undefined' ? require('./emoji-catalog.js').EMOJI_CATALOG : EMOJI_CATALOG;
  const version = typeof module !== 'undefined' ? require('./emoji-catalog.js').EMOJI_STRUCTURE_VERSION : EMOJI_STRUCTURE_VERSION;
  if (emotion?.status !== 'accepted') return null;
  const legacy = {happy:'grinning_smiling_eyes',sad:'crying',angry:'angry',neutral:'neutral'};
  if (emotion.label_space === 'vovi-six-roles') return null;
  const serMapping = typeof module !== 'undefined' ? require('./emoji-catalog.js').SER_EMOJI_MAPPING : SER_EMOJI_MAPPING;
  const id = emotion.label_space === 'vovi-seven-emotion-soft-labels' ? serMapping[emotion.label] : emotion.label_space === 'vovi-eight-roles' ? emotion.label : legacy[emotion.label];
  const item = catalog[id];
  if (!item) return null;
  return {text:' '+item.glyph,kind:'emotion-emoji',emotion_label:emotion.label,
    emoji_id:id,asset:item.asset,structure_version:version,
    aria_label:'추정 감정 표현: '+item.role,color:'#FFFFFF',font_weight:500};
}

function createEmotionEmojiElement(item) {
  const span = document.createElement('span');
  span.className = 'emotion-emoji'; span.dataset.emojiId = item.emoji_id;
  span.setAttribute('role','img'); span.setAttribute('aria-label',item.aria_label);
  const img = document.createElement('img');
  img.src = item.asset; img.alt = ''; img.draggable = false;
  img.width = 22; img.height = 22;
  // Preserve the survey stimulus rather than silently using an OS emoji font.
  img.addEventListener('error',()=>{span.dataset.assetError='true';span.title='이모지 이미지를 불러오지 못했습니다.';});
  span.append(img);
  return span;
}
function defaultEmotionIndicator() {
  return {...emotionEmojiSpan({status:'accepted',label:'neutral'}),aria_label:'기본 이모지: 중립 얼굴',display_source:'default'};
}
function nextEmotionIndicator(previous,emotion) {
  const detected=emotionEmojiSpan(emotion);
  return detected ? {...detected,display_source:'accepted_prediction'} : previous || defaultEmotionIndicator();
}
function paintEmotionIndicator(container,item,caption,enabled) {
  container.hidden=!enabled;
  if (!enabled) return;
  if (container.dataset.emojiId !== item.emoji_id || container.dataset.displaySource !== item.display_source) {
    container.replaceChildren(createEmotionEmojiElement(item));
    container.dataset.emojiId=item.emoji_id; container.dataset.displaySource=item.display_source;
  }
}
if (typeof module !== 'undefined') module.exports = {emotionEmojiSpan,createEmotionEmojiElement,defaultEmotionIndicator,nextEmotionIndicator,paintEmotionIndicator};
