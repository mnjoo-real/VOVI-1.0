/* Actual recorded-audio replay: no inferred emoji labels or calibrated VA. */
function temporalWindowAt(time, rows) {
  // Only reveal a window after its END, preserving the source-time availability.
  let low=0,high=rows.length;
  while(low<high){const middle=(low+high)>>1;if(rows[middle].end_seconds<=time)low=middle+1;else high=middle;}
  const row=rows[low-1];
  // A seek before the first result, or an uncovered gap, has no current evidence.
  return row && time-row.end_seconds<=1.1 ? row : null;
}
function validateTemporalRows(rows) {
  if(!Array.isArray(rows)||!rows.length)throw new Error('No VA observations');
  let previous=-Infinity;
  for(const row of rows){
    if(!Number.isFinite(row.start_seconds)||!Number.isFinite(row.end_seconds)||
       row.start_seconds<0||row.end_seconds<=row.start_seconds||row.end_seconds<=previous)
      throw new Error('Invalid VA timing');
    if(!['ok','exact_silence','error'].includes(row.status))throw new Error('Unknown VA status');
    if(row.status==='ok'&&(!Number.isFinite(row.valence)||!Number.isFinite(row.arousal)))
      throw new Error('Invalid VA prediction');
    previous=row.end_seconds;
  }
  return rows;
}
async function initializeVAReplay(){
  const audio=document.getElementById('audio'),v=document.getElementById('va-v'),a=document.getElementById('va-a');
  const clock=document.getElementById('va-time'),state=document.getElementById('va-state'),first=document.getElementById('speech-start');
  let rows=[];
  const paint=()=>{
    const time=audio.currentTime,row=temporalWindowAt(time,rows);
    clock.textContent=`${String(Math.floor(time/60)).padStart(2,'0')}:${String(Math.floor(time%60)).padStart(2,'0')}`;
    v.textContent=row?.status==='ok'?row.valence.toFixed(3):'—';
    a.textContent=row?.status==='ok'?row.arousal.toFixed(3):'—';
    state.textContent=!row?'현재 시각의 VA가 아직 없습니다.':row.status==='exact_silence'?'이 분석 구간은 완전 무음입니다.':
      row.status==='error'?'이 구간의 VA를 사용할 수 없습니다.':`${row.start_seconds.toFixed(1)}–${row.end_seconds.toFixed(1)}초 음성 · 원시 모델 예측`;
  };
  try{
    const response=await fetch('../fine%20tuning/results/speech-full-va/raw_va_windows.jsonl');
    if(!response.ok)throw new Error(`VA request failed: ${response.status}`);
    rows=validateTemporalRows((await response.text()).trim().split(/\r?\n/).map(line=>JSON.parse(line)));
    const timelineURL=new URL(new URL(location.href).searchParams.get('timeline'),location.href);
    const timelineResponse=await fetch(timelineURL);
    if(!timelineResponse.ok)throw new Error('Timeline unavailable');
    const timeline=await timelineResponse.json();
    const start=timeline.segments?.[0]?.start;
    if(Number.isFinite(start)){
      first.disabled=false;first.onclick=()=>{
        audio.currentTime=start;paint();
        audio.play().catch(()=>{state.textContent='오디오 재생 버튼을 눌러 주세요.';});
      };
    }
    for(const event of ['timeupdate','seeking','seeked','loadedmetadata','ended'])audio.addEventListener(event,paint);
    paint();
  }catch(error){state.textContent=`VA를 불러오지 못했습니다: ${error.message}`;}
}
if(typeof document!=='undefined')initializeVAReplay();
if(typeof module!=='undefined')module.exports={temporalWindowAt,validateTemporalRows};
