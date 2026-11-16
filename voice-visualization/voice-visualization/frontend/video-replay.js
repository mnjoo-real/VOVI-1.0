/* All display state comes from video time; processing completion times are ignored. */
function replayStateAt(time, events, emotionAPI) {
  let active=null, indicator=emotionAPI.defaultEmotionIndicator();
  for (const event of events) {
    const start=event.words?.[0]?.start ?? event.start;
    if (start>time) break;
    indicator=emotionAPI.nextEmotionIndicator(indicator,event.emotion);
    const end=event.words?.at(-1)?.end ?? event.end;
    if (time>=start && time<end) active=event;
  }
  return {active,indicator,elapsed:active ? time-(active.words?.[0]?.start ?? active.start) : 0};
}
function rawVAAt(time, observations) {
  let selected=null;
  for(const row of observations) {
    if(row.start_seconds>time)break;
    if(time>=row.start_seconds && time<row.end_seconds)selected=row;
  }
  return selected;
}
if(typeof module!=='undefined')module.exports={replayStateAt,rawVAAt};
if(typeof document!=='undefined')void initializeVideoReplay();
async function initializeVideoReplay() {
  const get=id=>document.getElementById(id),video=get('video'),select=get('videos'),condition=get('condition');
  const emotionAPI={defaultEmotionIndicator,nextEmotionIndicator};
  let events=[],observations=[],vaError='',generation=0,last='',frame=null;
  function render() {
    const state=replayStateAt(video.currentTime,events,emotionAPI);
    const spans=liveSpans(state.active,condition.value==='stt'?'stt':'ahn',state.elapsed);
    const signature=JSON.stringify(spans);
    if(signature!==last) {
      const nodes=spans.map(item=>{const span=document.createElement('span');span.textContent=item.text;
        span.style.color=item.color||'#fff';span.style.fontWeight=item.font_weight||500;return span;});
      get('caption').replaceChildren(...nodes);get('caption').hidden=!spans.length;last=signature;
    }
    paintEmotionIndicator(get('emotion-indicator'),state.indicator,get('caption'),condition.value==='ahn_emoji');
    const row=rawVAAt(video.currentTime,observations);
    const valid=row?.status==='ok' && Number.isFinite(row.valence) && Number.isFinite(row.arousal);
    for(const [id,key] of [['v','valence'],['a','arousal']]) {
      get('va-'+id).textContent=valid?row[key].toFixed(3):'—';
      get('va-'+id+'-bar').hidden=!valid;
      if(valid)get('va-'+id+'-bar').value=Math.max(0,Math.min(1,row[key]));
    }
    get('va-state').textContent=vaError || (valid?`${row.start_seconds.toFixed(1)}–${row.end_seconds.toFixed(1)}초 · 원시 VA · 막대 범위 0–1`:
      row?'이 발화의 VA를 사용할 수 없습니다.':'현재 시각의 VA 없음');
  }
  function tick(){render();frame=video.paused||video.ended?null:requestAnimationFrame(tick);}
  video.addEventListener('play',()=>{if(frame===null)tick();});
  video.addEventListener('pause',()=>{if(frame!==null)cancelAnimationFrame(frame);frame=null;render();});
  for(const event of ['timeupdate','seeking','seeked','loadedmetadata','ended','ratechange'])video.addEventListener(event,render);
  condition.onchange=render;
  video.addEventListener('error',()=>{get('status').textContent='영상 파일을 읽을 수 없습니다. 저장된 video.mp4와 서버 연결을 확인하세요.';});
  get('fullscreen').onclick=()=>get('stage').requestFullscreen?.().catch(error=>{get('status').textContent=error.message;});
  async function choose(item) {
    const request=++generation;video.pause();events=[];observations=[];vaError='';render();
    get('status').textContent='저장된 분석을 읽는 중...';
    try {
      const response=await fetch(item.events,{cache:'no-store'});
      if(!response.ok)throw new Error(`분석 JSON HTTP ${response.status}`);
      const data=await response.json();
      if(request!==generation)return;
      events=data.events.filter(e=>e.final && e.text).sort((a,b)=>(a.words?.[0]?.start??a.start)-(b.words?.[0]?.start??b.start));
      if(item.va) {
        try {
          const vaResponse=await fetch(item.va,{cache:'no-store'});
          if(!vaResponse.ok)throw new Error(`VA HTTP ${vaResponse.status}`);
          const vaData=await vaResponse.json();
          if(request!==generation)return;
          observations=vaData.observations.sort((a,b)=>a.start_seconds-b.start_seconds);
        }catch(error){if(request!==generation)return;vaError='VA 읽기 실패: '+error.message;}
      }else vaError='이 저장본에 VA 파일이 없습니다. VA 업데이트를 적용하세요.';
      video.src=item.video;video.load();render();
      get('status').textContent=`준비 완료 · ${item.name} · 확정 자막 ${events.length}개 · 언어 ${item.language} · GPU 분석 저장본`;
    } catch(error){if(request===generation)get('status').textContent=error.message;}
  }
  try {
    const response=await fetch('manifest.json',{cache:'no-store'});
    if(!response.ok)throw new Error(`분석 목록 HTTP ${response.status}`);
    const manifest=await response.json();
    if(!manifest.videos?.length)throw new Error('완료된 분석이 없습니다. GPU 전처리를 먼저 실행하세요.');
    manifest.videos.forEach((item,i)=>{const option=document.createElement('option');option.value=i;option.textContent=item.name;select.append(option);});
    select.disabled=false;select.onchange=()=>void choose(manifest.videos[Number(select.value)]);
    await choose(manifest.videos[0]);
  }catch(error){get('status').textContent=error.message;}
}
