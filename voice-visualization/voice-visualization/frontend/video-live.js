/* Uses the existing live API, renderer and trained SER mapping; no future PCM. */
function availableVideoSamples(time, length, rate = 16000) {
  return Math.min(length, Math.max(0, Math.floor(time * rate)));
}
if (typeof module !== 'undefined') module.exports = {availableVideoSamples};
if (typeof document !== 'undefined') void initializeVideoLive();

async function initializeVideoLive() {
  const get = id => document.getElementById(id);
  const video = get('video'), status = get('status'), select = get('videos');
  let manifest, pageAccess, state = null, records = [], current = null, pending = [], shownAt = 0;
  let indicator = defaultEmotionIndicator(), lastPaint = '';
  async function api(path, run, body) {
    const controller = new AbortController(), timer = setTimeout(() => controller.abort(), 120000);
    try {
      const response = await fetch('/api/live/' + path, {method:'POST', signal:controller.signal,
        headers:{'X-Live-Page-Access':pageAccess,
          ...(run ? {'Content-Type':'application/octet-stream','X-Live-Session':run.token,'X-Live-Sequence':String(run.sequence)} : {})}, body});
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
      return data;
    } finally { clearTimeout(timer); }
  }
  function accept(data, run) {
    run.sequence = data.next_sequence;
    for (const event of data.events) {
      if (event.final && event.text) {
        const record = {...event, received_video_seconds:video.currentTime,
          response_after_speech_seconds:Math.max(0, video.currentTime-(event.words.at(-1)?.end ?? event.end))};
        records.push(record); pending.push(record); get('export').disabled = false;
        if (pending.length > 20) throw new Error('Caption presentation backlog exceeded 20 utterances. Stop and use a faster model/runtime.');
        get('partial').textContent = '';
      } else if (!event.final) get('partial').textContent = event.text || '';
    }
    get('metrics').textContent = JSON.stringify({video_seconds:video.currentTime,
      processed_audio_seconds:run.cursor/16000,
      pending_audio_seconds:Math.max(0,video.currentTime-run.cursor/16000),
      latest_response_after_speech_seconds:records.at(-1)?.response_after_speech_seconds,
      server:data.metrics, latest_event:data.events.at(-1)?.metrics,
      granularity:data.events.at(-1)?.words?.[0]?.granularity},null,2);
  }
  function controls(active) {
    get('start').disabled=active; select.disabled=active;
    get('pause').disabled=!active; get('stop').disabled=!active;
  }
  async function fail(error, run) {
    video.pause();
    if (run?.token) { try { await api('abort',run); } catch {} }
    if (state===run) state=null;
    controls(false); status.textContent='Error: '+error.message;
  }
  async function pump() {
    const run=state;
    if (!run || !run.ready || run.busy) return;
    run.busy=true;
    try {
      // Sequential requests preserve API sequence and bound memory. Each request
      // ends at or before the currently played timestamp (including a final tail).
      let available=availableVideoSamples(video.currentTime,run.pcm.length);
      if (run.stopping) available=run.stopSample;
      const remaining=available-run.cursor;
      if (remaining>=run.chunk || (run.stopping && remaining>0)) {
        const end=run.cursor+Math.min(run.chunk,remaining);
        const data=await api('chunk',run,run.pcm.slice(run.cursor,end));
        run.cursor=end; accept(data,run);
      } else if (run.stopping && remaining<=0) {
        accept(await api('finish',run,new Float32Array()),run);
        state=null; controls(false); status.textContent='Finished. Remaining finalized captions are displayed below the current video frame. Save session JSON to keep results.';
      }
      if (state===run && !run.stopping && video.currentTime-run.cursor/16000>12) {
        throw new Error('GPU processing is over 12 seconds behind the video. Playback stopped; save results and restart with a faster runtime/model.');
      }
    } catch (error) { await fail(error,run); }
    finally { run.busy=false; }
  }
  function stop() {
    if (!state || state.stopping) return;
    video.pause(); state.stopping=true;
    state.stopSample=availableVideoSamples(video.currentTime,state.pcm.length);
    get('pause').disabled=true; get('stop').disabled=true;
    status.textContent='Flushing audio up to the current video position...';
  }
  function paint() {
    const now=performance.now();
    if (current && now-shownAt>1000*(Math.max(0,(current.words.at(-1)?.end ?? current.end)-(current.words[0]?.start ?? current.start))+1.5)) current=null;
    if (!current && pending.length) {current=pending.shift();shownAt=now;indicator=nextEmotionIndicator(indicator,current.emotion);}
    const spans=liveSpans(current,'ahn',(now-shownAt)/1000), serialized=JSON.stringify(spans);
    if (serialized!==lastPaint) {
      const nodes=spans.map(item=>{const span=document.createElement('span');span.textContent=item.text;
        span.style.color=item.color || '#fff';span.style.fontWeight=item.font_weight || 500;return span;});
      get('caption').replaceChildren(...nodes);get('caption').hidden=!spans.length;lastPaint=serialized;
    }
    paintEmotionIndicator(get('emoji'),indicator,get('caption'),Boolean(current));
  }
  get('start').onclick=async()=>{
    controls(true);records=[];current=null;pending=[];get('partial').textContent='';get('export').disabled=true;
    get('pause').disabled=true;get('stop').disabled=true;
    indicator=defaultEmotionIndicator();paint();
    const item=manifest.videos[Number(select.value)], run={sequence:0,cursor:0,busy:false,stopping:false};state=run;
    try {
      status.textContent='Loading PCM and allocating GPU session...';
      const response=await fetch(item.pcm);
      if (!response.ok) throw new Error('PCM unavailable: '+response.status);
      run.pcm=new Float32Array(await response.arrayBuffer());
      const setup=await api('start',null,JSON.stringify({emotion:true}));run.token=setup.session;run.setup=setup;
      if (!setup.emotion_available) throw new Error(setup.emotion_warning || 'Emotion model unavailable');
      run.chunk=Math.round(setup.chunk_seconds*setup.sample_rate);
      if (setup.sample_rate!==16000) throw new Error('Expected 16 kHz PCM');
      video.src=item.video;video.load();video.currentTime=0;
      await video.play();run.ready=true;get('pause').disabled=false;get('stop').disabled=false;
      status.textContent='Live GPU analysis running. Captions are delayed by endpoint detection and inference.';
    } catch(error) {await fail(error,run);}
  };
  get('pause').onclick=async()=>{
    try {if(video.paused) await video.play();else video.pause();}
    catch(error){await fail(error,state);}
  };
  get('stop').onclick=stop;video.addEventListener('ended',stop);
  video.addEventListener('error',()=>{if(state)void fail(new Error('Video cannot be played; inspect the MP4 conversion output.'),state);});
  get('fullscreen').onclick=()=>get('stage').requestFullscreen?.().catch(error=>{status.textContent=error.message;});
  get('export').onclick=()=>{
    const data={version:'live-v1',source:manifest.videos[Number(select.value)],language:manifest.language,
      policy:'Actual paced video PCM, no future samples; delayed existing liveSpans rendering',events:records};
    const url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));
    const link=document.createElement('a');link.href=url;link.download='vovi-video-session.json';link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
  };
  const pumpTimer=setInterval(()=>void pump(),50), paintTimer=setInterval(paint,30);
  window.addEventListener('pagehide',()=>{clearInterval(pumpTimer);clearInterval(paintTimer);
    if(state?.token)fetch('/api/live/abort',{method:'POST',headers:{'X-Live-Session':state.token,'X-Live-Page-Access':pageAccess},keepalive:true}).catch(()=>{});});
  try {
    const accessResponse=await fetch('/api/live/page-access',{cache:'no-store'});
    if(!accessResponse.ok)throw new Error('Page authentication unavailable. Update the notebook server and restart it.');
    pageAccess=(await accessResponse.json()).access_token;
    if(!pageAccess)throw new Error('Page authentication token missing');
    const response=await fetch('../data/video_live/manifest.json');
    if(!response.ok)throw new Error('Video manifest unavailable');manifest=await response.json();
    manifest.videos.forEach((item,index)=>{const option=document.createElement('option');option.value=index;option.textContent=item.name;select.append(option);});
    if(!manifest.videos.length)throw new Error('No prepared videos');
    controls(false);status.textContent='Ready. Select a video and press Start. STT language: '+manifest.language;
  } catch(error){status.textContent=error.message;}
}
