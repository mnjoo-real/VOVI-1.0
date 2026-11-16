"""Explicitly synthetic browser capture/inference integration, not listening evidence."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def browser_check(rpc, evaluate, wait, base, emotion=False):
    rpc('Page.navigate', {'url':base+'/frontend/live.html'})
    wait("document.getElementById('start') && typeof PCMResampler === 'function'")
    if emotion:
        evaluate("ui['emotion-enabled'].checked=true;ui.condition.value='ahn_emoji';paint()")
        assert evaluate("emotionIndicator.dataset.emojiId === 'neutral' && !emotionIndicator.hidden")
    evaluate("ui.start.click()")
    wait("(run?.captured > 16000 && records.length > 0) || ui.status.textContent.startsWith('오류:')")
    assert evaluate("!ui.status.textContent.startsWith('오류:')"), evaluate("ui.status.textContent")
    active = evaluate("({captured:run.captured, sequence:run.sequence, context_rate:run.context.sampleRate, records:records.length, text:ui.history.textContent, status:ui.status.textContent})")
    assert active['sequence'] > 0 and active['captured'] > 16000
    assert active['text'] and active['records'] > 0
    wait("ui.caption.textContent.length > 0")
    if emotion:
        assert evaluate("records[0].emotion.modality === 'audio+text'")
        assert evaluate("!emotionIndicator.hidden && emotionIndicator.querySelectorAll('.emotion-emoji').length === 1")
        wait("emotionIndicator.querySelector('.emotion-emoji img')?.naturalWidth > 0")
        assert evaluate("emotionIndicator.querySelector('.emotion-emoji').dataset.emojiId === 'grinning_smiling_eyes'")
        assert evaluate("ui['emotion-enabled'].disabled")
        assert evaluate("ui.caption.querySelectorAll('.emotion-emoji').length === 0 && Math.abs(emotionIndicator.getBoundingClientRect().x+emotionIndicator.offsetWidth/2-(ui.caption.getBoundingClientRect().x+ui.caption.offsetWidth/2))<2 && emotionIndicator.getBoundingClientRect().bottom<ui.caption.getBoundingClientRect().top")
    evaluate("ui.condition.value='stt';ui.condition.dispatchEvent(new Event('change'))")
    assert evaluate("ui.caption.textContent.length > 0")
    if emotion:
        assert evaluate("emotionIndicator.hidden && ui.caption.querySelectorAll('.emotion-emoji').length === 0")
        assert evaluate("ui['emotion-status'].hidden")
        evaluate("ui.condition.value='ahn_emoji';ui.condition.dispatchEvent(new Event('change'))")
        assert evaluate("!emotionIndicator.hidden && emotionIndicator.querySelectorAll('.emotion-emoji').length === 1")
    evaluate("ui.stop.click()")
    wait("run === null && !ui.start.disabled && ui.stop.disabled")
    stopped = evaluate("({records:records.length, ids:records.map(e=>e.id), final:records.every(e=>e.final), export_enabled:!ui.export.disabled, status:ui.status.textContent})")
    assert stopped['final'] and stopped['export_enabled']
    assert len(stopped['ids']) == len(set(stopped['ids']))
    # Restart proves the old session/stream does not leak into the next one.
    evaluate("ui.start.click()")
    wait("run?.captured > 16000 && records.length > 0")
    evaluate("ui.stop.click()")
    wait("run === null && !ui.start.disabled")
    if emotion:
        assert evaluate("recordingMetadata.emotion.provider === 'synthetic_audio_text_test'")
        # All eight assets and uncertain-state suppression through the actual renderer.
        evaluate("presentation=[];current={final:true,start:0,end:60,text:'구조 표시 검사',words:[{start:0,end:60,text:'구조 표시 검사',separator:'',display_units:[{text:'구조 표시 검사'}]}]};shownAt=performance.now();ui.condition.value='ahn_emoji'")
        for eid in ('crying','neutral','relieved','anxious_sweat','grinning_smiling_eyes','angry','open_mouth','heart_eyes'):
            evaluate("current.emotion={status:'accepted',label_space:'vovi-eight-roles',label:"+json.dumps(eid)+"};lastRender=''")
            wait("emotionIndicator.querySelector('.emotion-emoji')?.dataset.emojiId === "+json.dumps(eid)+" && emotionIndicator.querySelector('.emotion-emoji img')?.naturalWidth > 0")
        evaluate("current.emotion={status:'uncertain',label:'neutral'};lastRender=''")
        wait("emotionIndicator.dataset.emojiId === 'heart_eyes' && !emotionIndicator.hidden")
        # Also exercise the actual replay page using the separately prepared copy.
        rpc('Page.navigate',{'url':base+'/frontend/?timeline=../data/processed/sample_final_emoji_timeline.json'})
        wait("document.getElementById('status')?.textContent.startsWith('Ready.')")
        evaluate("document.getElementById('condition').selectedIndex=2;document.getElementById('condition').dispatchEvent(new Event('change'));document.getElementById('audio').currentTime=1;document.getElementById('audio').dispatchEvent(new Event('timeupdate'))")
        wait("document.querySelectorAll('.emotion-emoji').length === 1")
        wait("document.querySelector('.emotion-emoji img')?.naturalWidth > 0")
        evaluate("document.getElementById('condition').value='stt';document.getElementById('condition').dispatchEvent(new Event('change'))")
        assert evaluate("document.getElementById('emotion-indicator').hidden")
    report = dict(status='PASS', evidence='synthetic microphone signal, ASR and pitch; actual AudioWorklet/resampling/HTTP/renderer',
                  active=active, stopped=stopped, restart=True, human_quality_validation=False)
    report['emotion_overlay'] = emotion
    report['emotion_replay'] = emotion
    report['confirmed_eight_asset_rendering'] = emotion
    filename = 'emotion_browser_report.json' if emotion else 'live_browser_report.json'
    (ROOT/'data/validation'/filename).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print('Live browser capture, transport, final flush, condition switch and restart: PASS', flush=True)
