"""Optional isolated headless-Chrome check of real 5.6 artifacts and review UI."""
import base64
import argparse
from functools import partial
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from urllib.request import urlopen
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.serve import ReplayHandler

class Quiet(ReplayHandler):
    def log_message(self,*args): pass

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ui-preview',action='store_true',help='Capture existing live idle UI and actual-model recorded replay; no microphone inference')
    parser.add_argument('--live',action='store_true',help='Check real microphone capture/PCM transport using explicitly synthetic ASR')
    parser.add_argument('--emotion',action='store_true',help='With --live, check synthetic multimodal emoji condition')
    parser.add_argument("--human-review",action="store_true",help="Check the Milestone 5.7 blind workflow instead")
    parser.add_argument("--korean-review",action="store_true",help="Check corrected Korean Milestone 5.7R workflow")
    parser.add_argument("--production-migration",action="store_true",help="Check continuous production captions for Milestone 5.8")
    parser.add_argument('--syllable-alignment',action='store_true',help='Check unchanged word renderers and Milestone 6 inspection UI')
    parser.add_argument('--alignment-validation',action='store_true',help='Check isolated Korean Milestone 6.5 validation workflow')
    parser.add_argument('--playback-integrity-audit',action='store_true',help='Capture native legacy review PCM to reproduce source-position errors')
    parser.add_argument('--review-base-url',help='Use an existing local server for corrected playback checks')
    args = parser.parse_args()
    if args.emotion:
        args.live = True
    chrome = shutil.which("chrome") or str(Path(os.environ.get("ProgramFiles", "C:/Program Files"))/"Google/Chrome/Application/chrome.exe")
    if args.live:
        from backend.live import LiveConfig
        from scripts.serve_live import LiveServer
        from tests.test_live import FakeModels, track
        import backend.live as live_module
        live_module.live_pitch = track  # Explicit synthetic acoustic test, no model/JIT cost.
        models = FakeModels()
        models.provider = None
        models.alignment_error = 'synthetic browser test, not human evidence'
        if args.emotion:
            from types import SimpleNamespace
            models.emotion = SimpleNamespace(metadata={'provider':'synthetic_audio_text_test'},
                analyze=lambda audio,text: {'status':'accepted','label':'happy','emoji':'😊','modality':'audio+text','confidence':.9})
        server = LiveServer(('127.0.0.1',0),LiveConfig(partial_interval_seconds=.5, max_utterance_seconds=1), models)
    else:
        server = ThreadingHTTPServer(("127.0.0.1",0),partial(Quiet,directory=str(ROOT)))
    threading.Thread(target=server.serve_forever,daemon=True).start()
    with socket.socket() as allocation:
        allocation.bind(("127.0.0.1",0)); port = allocation.getsockname()[1]
    profile = tempfile.mkdtemp(prefix="vovi-56-chrome-")
    audio_flags = ['--use-fake-ui-for-media-stream','--use-fake-device-for-media-stream'] if args.live else []
    process = subprocess.Popen([chrome,*audio_flags,"--headless=new","--disable-gpu","--no-first-run",f"--remote-debugging-port={port}",
                                "--remote-allow-origins=*","--autoplay-policy=no-user-gesture-required","--window-size=1280,1400",f"--user-data-dir={profile}","about:blank"],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    connection = None
    try:
        deadline = time.monotonic()+25
        while True:
            try:
                with urlopen(f"http://127.0.0.1:{port}/json",timeout=2) as response: pages = json.load(response)
                websocket = next(p["webSocketDebuggerUrl"] for p in pages if p["type"] == "page"); break
            except Exception:
                if time.monotonic()>deadline: raise RuntimeError("Headless Chrome debugging unavailable")
                time.sleep(.2)
        from urllib.parse import urlsplit
        target = urlsplit(websocket)
        connection = socket.create_connection((target.hostname,target.port),timeout=15)
        key = base64.b64encode(os.urandom(16)).decode()
        connection.sendall(f"GET {target.path} HTTP/1.1\r\nHost: {target.netloc}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n".encode())
        handshake = b""
        while not handshake.endswith(b"\r\n\r\n"): handshake += connection.recv(1)
        if b"101" not in handshake.split(b"\r\n")[0]: raise RuntimeError("Websocket upgrade failed")
        identifier = 0
        def exact(n):
            data = b""
            while len(data)<n:
                chunk = connection.recv(n-len(data))
                if not chunk: raise RuntimeError("Browser closed connection")
                data += chunk
            return data
        def rpc(method,params=None):
            nonlocal identifier
            identifier += 1
            payload = json.dumps({"id":identifier,"method":method,"params":params or {}}).encode(); n = len(payload); mask = os.urandom(4)
            header = bytes([0x81,0x80|n]) if n<126 else bytes([0x81,0x80|126])+struct.pack("!H",n) if n<65536 else bytes([0x81,0x80|127])+struct.pack("!Q",n)
            connection.sendall(header+mask+bytes(v^mask[i%4] for i,v in enumerate(payload)))
            while True:
                header = exact(2); length = header[1]&127
                if length == 126: length = struct.unpack("!H",exact(2))[0]
                elif length == 127: length = struct.unpack("!Q",exact(8))[0]
                message = json.loads(exact(length))
                if message.get("id") == identifier:
                    if "error" in message: raise RuntimeError(message["error"])
                    return message["result"]
        def evaluate(expression):
            result = rpc("Runtime.evaluate",{"expression":expression,"awaitPromise":True,"returnByValue":True})
            if result.get("exceptionDetails"): raise RuntimeError(result["exceptionDetails"])
            return result["result"].get("value")
        def wait(expression):
            deadline = time.monotonic()+25
            while not evaluate(expression):
                if time.monotonic()>deadline: raise RuntimeError(f"Browser condition timed out: {expression}")
                time.sleep(.1)
        if args.ui_preview:
            base=f'http://127.0.0.1:{server.server_port}'
            rpc('Page.navigate',{'url':base+'/frontend/live.html'})
            wait("document.getElementById('start') && typeof liveSpans === 'function'")
            evaluate("document.getElementById('condition').value='ahn_emoji';document.getElementById('condition').dispatchEvent(new Event('change'))")
            wait("document.querySelector('#emotion-indicator img')?.naturalWidth>0")
            rpc('Emulation.setDeviceMetricsOverride',{'width':1100,'height':850,'deviceScaleFactor':1,'mobile':False})
            evaluate("document.fonts.ready")
            for name,expression in [('current_live_ui.png',None),('current_emotion_replay_ui.png','replay')]:
                if expression:
                    rpc('Page.navigate',{'url':base+'/frontend/?timeline=../data/processed/sample_final_emoji_timeline.json'})
                    wait("document.getElementById('status')?.textContent.startsWith('Ready.') && document.getElementById('audio').readyState>=2")
                    evaluate("document.getElementById('condition').selectedIndex=2;document.getElementById('condition').dispatchEvent(new Event('change'));document.getElementById('audio').currentTime=1;document.getElementById('audio').dispatchEvent(new Event('timeupdate'))")
                    wait("document.querySelector('.emotion-emoji img')?.naturalWidth>0")
                    evaluate("document.fonts.ready")
                screenshot=rpc('Page.captureScreenshot',{'format':'png','captureBeyondViewport':False})
                (ROOT/'data/validation'/name).write_bytes(base64.b64decode(screenshot['data']))
                print('Captured '+name,flush=True)
            return
        if args.live:
            from scripts.check_live_browser import browser_check
            browser_check(rpc,evaluate,wait,f'http://127.0.0.1:{server.server_port}',emotion=args.emotion)
            return
        if args.playback_integrity_audit:
            from scripts.audit_alignment_playback import browser_audit
            browser_audit(rpc,evaluate,wait,f'http://127.0.0.1:{server.server_port}')
            return
        if args.alignment_validation:
            from scripts.check_alignment_playback_browser import browser_check
            browser_check(rpc,evaluate,wait,args.review_base_url or f'http://127.0.0.1:{server.server_port}')
            return
        if args.production_migration or args.syllable_alignment:
            full=json.loads((ROOT/'data/processed/speech_full_timeline.json').read_text(encoding='utf-8'))
            debug=json.loads((ROOT/'data/processed/speech_debug_timeline.json').read_text(encoding='utf-8'))
            report=json.loads((ROOT/'data/validation/milestone_5_8_report.json').read_text(encoding='utf-8'))
            observations=[]
            def load_timeline(name):
                rpc('Page.navigate',{'url':f'http://127.0.0.1:{server.server_port}/frontend/?timeline=../data/processed/{name}&debug=1'})
                wait("document.getElementById('status')?.textContent.startsWith('Ready.') && document.getElementById('audio').readyState>=2")
            def seek(time_value):
                evaluate(f"document.getElementById('audio').pause();document.getElementById('audio').currentTime={time_value};document.getElementById('audio').dispatchEvent(new Event('timeupdate'))")
                wait(f"Math.abs(document.getElementById('audio').currentTime-{time_value})<.02")
            def condition(value):
                evaluate(f"document.getElementById('condition').value={json.dumps(value)};document.getElementById('condition').dispatchEvent(new Event('change'))")
            def check_word(timeline,word,label):
                time_value=word['start']+.01;seek(time_value);condition('ahn')
                segment=next(s for s in timeline['segments'] if any(w['id']==word['id'] for w in s['words']))
                visible=[w for w in segment['words'] if w['start']<=time_value];index=next(i for i,w in enumerate(visible) if w['id']==word['id'])
                actual=evaluate(f"(()=>{{let s=document.querySelectorAll('.word-text')[{index}];return s?{{text:s.textContent,color:s.style.color,weight:s.style.fontWeight}}:null}})()")
                hex_color=word['visual']['color'];rgb='rgb('+', '.join(str(int(hex_color[i:i+2],16)) for i in (1,3,5))+')'
                assert actual and actual['text']==word['text'] and actual['color']==rgb and int(actual['weight'])==word['visual']['font_weight']
                expected_cues={key:sum(bool(w['visual'].get(key+'_marker')) for w in visible) for key in ('emphasis','extension','pause_before')}
                assert evaluate("document.querySelectorAll('.emphasis-marker').length")==expected_cues['emphasis']
                assert evaluate("document.querySelectorAll('.extension-marker').length")==expected_cues['extension']
                assert evaluate("document.querySelectorAll('.pause-marker').length")==expected_cues['pause_before']
                observations.append({'case':label,'id':word['id'],'source_time':time_value,'text':word['text'],'color':word['visual']['color'],'font_weight':word['visual']['font_weight'],'passed':True})
            load_timeline('speech_debug_timeline.json')
            word=next(w for s in debug['segments'] for w in s['words'] if w['visual']['color']!='#FFFFFF' and w['end']-w['start']>.4)
            seek(word['start']+.01);condition('stt')
            segment=next(s for s in debug['segments'] if any(w['id']==word['id'] for w in s['words']))
            assert evaluate("document.getElementById('caption').textContent")==segment['text']
            assert evaluate("Array.from(document.querySelectorAll('#caption span')).every(s=>s.style.color==='rgb(255, 255, 255)' && s.style.fontWeight==='500')")
            assert evaluate("document.querySelectorAll('.emphasis-marker,.extension-marker,.pause-marker').length")==0
            check_word(debug,word,'debug continuous color')
            screenshot=rpc('Page.captureScreenshot',{'format':'png','captureBeyondViewport':False})
            (ROOT/('data/validation/milestone_6_word_renderer.png' if args.syllable_alignment else 'data/validation/milestone_5_8_debug_ahn.png')).write_bytes(base64.b64decode(screenshot['data']))
            evaluate("document.getElementById('audio').play()")
            wait("!document.getElementById('audio').paused")
            time_before=evaluate("document.getElementById('audio').currentTime")
            condition('stt')
            assert evaluate("!document.getElementById('audio').paused && document.getElementById('audio').currentTime")>=time_before
            condition('ahn');evaluate("document.getElementById('audio').pause()")
            seek(30);seek(5);evaluate("document.getElementById('restart').click()")
            assert evaluate("document.getElementById('audio').currentTime")==0
            load_timeline('speech_full_timeline.json')
            lookup={w['id']:w for s in full['segments'] for w in s['words']}
            cases=[('continuous-only colored',report['color_examples']['newly_colored'][0]['id']),
                   ('new emphasis',report['added_emphasis'][0]['id']),('isolated-only now white',report['color_examples']['lost_to_white'][0]['id']),
                   ('pause',next(w['id'] for w in lookup.values() if w['style']['pause_before'])),
                   ('extension',next(w['id'] for w in lookup.values() if w['style']['extension'])),
                   ('weight 900',next(w['id'] for w in lookup.values() if w['visual']['font_weight']==900))]
            for label,canonical_id in cases:check_word(full,lookup[canonical_id],label)
            result={'milestone':'5.8','passed':True,'Only_STT':'PASS: unchanged plain white/500 pop-on; no Ahn cues',
                    'Ahn':'PASS: production continuous colors, recomputed emphasis and unchanged independent cues/weights',
                    'playback':'PASS: native debug audio, play/pause, seeking, condition switch without restart and restart',
                    'spot_checks':observations,'human_perception_claimed':False}
            if args.syllable_alignment:
                review=json.loads((ROOT/'data/validation/milestone_6_inspection_set.json').read_text(encoding='utf-8'))
                rpc('Page.navigate',{'url':f'http://127.0.0.1:{server.server_port}/frontend/alignment.html'})
                wait("document.getElementById('alignment-status')?.textContent.startsWith('준비 완료:') && document.getElementById('alignment-audio').readyState>=2")
                assert evaluate("document.getElementById('alignment-position').textContent")==f"1 / {len(review['samples'])}"
                evaluate("document.getElementById('alignment-context').click()")
                wait("!document.getElementById('alignment-audio').paused")
                assert abs(evaluate("document.getElementById('alignment-audio').currentTime")-review['samples'][0]['context_start'])<1
                evaluate("document.getElementById('alignment-audio').pause();document.getElementById('alignment-whole').click()")
                wait("!document.getElementById('alignment-audio').paused")
                assert abs(evaluate("document.getElementById('alignment-audio').currentTime")-review['samples'][0]['start'])<1
                sample_index=next(i for i,s in enumerate(review['samples']) if any(u['start'] is not None for u in s['units']))
                evaluate(f"document.getElementById('alignment-audio').pause();for(let i=0;i<{sample_index};i++)document.getElementById('alignment-next').click()")
                sample=review['samples'][sample_index];unit_index=next(i for i,u in enumerate(sample['units']) if u['start'] is not None);unit=sample['units'][unit_index]
                # CTC-labelled intervals may be a single 20 ms frame: observe the
                # actual play event instead of requiring playback still be active
                # after a polling round trip.
                assert evaluate(f"new Promise(resolve=>{{document.getElementById('alignment-audio').addEventListener('play',()=>resolve(true),{{once:true}});document.querySelectorAll('.alignment-syllable-play')[{unit_index}].click()}})")
                assert abs(evaluate("document.getElementById('alignment-audio').currentTime")-unit['start'])<.2
                wait("document.getElementById('alignment-audio').paused")
                assert evaluate("document.getElementById('alignment-audio').currentTime")<=unit['end']+.12
                evaluate("document.getElementById('alignment-next').click();document.getElementById('alignment-prev').click()")
                assert evaluate("document.getElementById('alignment-word').textContent")==sample['text']
                assert evaluate("document.querySelectorAll('input[name=alignment-judgment]').length")==5
                assert evaluate("(()=>{let r={dataset_id:'test',samples:[{word_id:'test'}]};return exportAlignmentJudgments(r,{}).manual_validation_completed===false})()")
                evaluate("window.inspectionExportCaptured=false;HTMLAnchorElement.prototype.click=function(){window.inspectionExportCaptured=this.download==='milestone_6_alignment_judgments.json'};document.getElementById('alignment-export').click()")
                assert evaluate('window.inspectionExportCaptured')
                screenshot=rpc('Page.captureScreenshot',{'format':'png','captureBeyondViewport':False})
                (ROOT/'data/validation/milestone_6_inspection_preview.png').write_bytes(base64.b64decode(screenshot['data']))
                result.update(milestone=6,alignment_inspection={'passed':True,'sample_count':len(review['samples']),
                              'context_word_syllable_playback':'PASS','next_previous':'PASS','empty_judgment_export':'PASS',
                              'human_judgments_written':False})
            output='milestone_6_browser_validation.json' if args.syllable_alignment else 'milestone_5_8_browser_validation.json'
            (ROOT/'data/validation'/output).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
            print(json.dumps(result,ensure_ascii=True),flush=True);return
        url = f"http://127.0.0.1:{server.server_port}/frontend/validation.html" + ("?review=milestone_5_7r" if args.korean_review else "?review=milestone_5_7" if args.human_review else "")
        rpc("Page.navigate",{"url":url})
        ready = "document.getElementById('validation-status')?.textContent.includes('새 한국어 검증이 준비')" if args.korean_review else "document.getElementById('validation-status')?.textContent.startsWith('Ready:')"
        wait(ready)
        if args.korean_review:
            checks = {}
            review = json.loads((ROOT/"data/validation/milestone_5_7r_review_set.json").read_text(encoding="utf-8"))
            old = json.loads((ROOT/"data/validation/milestone_5_7_review_set.json").read_text(encoding="utf-8"))
            old_key = "vovi-human-5-7-"+old["dataset_id"]
            old_value = json.dumps({"dataset_id":old["dataset_id"],"position":55,"completed":56,"events":[{"event_id":old["events"][0]["event_id"],"note":"OLD AUTOMATED CHECK ONLY","submitted":True,"judgments":{"extension":"clearly_elongated"}}]})
            evaluate(f"localStorage.setItem({json.dumps(old_key)},{json.dumps(old_value)})")
            rpc("Page.reload");wait(ready)
            assert evaluate("document.getElementById('progress').textContent.includes('검증 완료: 0 / 56') && document.getElementById('progress').textContent.includes('남은 항목: 56') && document.getElementById('human-position').textContent.includes('현재 항목: 1') && document.getElementById('note').value === ''")
            assert evaluate(f"localStorage.getItem({json.dumps(old_key)})") == old_value
            checks["old_storage_isolation"] = "PASS: completed old namespace remains untouched; corrected review starts at 0/56, event 1, blank answers"
            event = next(e for e in review["events"] if "continuous_only_f0" in e["categories"])
            evaluate(f"document.getElementById('event').value={json.dumps(event['event_id'])};document.getElementById('event').dispatchEvent(new Event('change'))")
            assert evaluate("!document.getElementById('human-f0_plausibility') && document.getElementById('human-clearly_voiced') && document.getElementById('tone-panel').hidden")
            wait("document.getElementById('event-audio').readyState>=2")
            evaluate("document.getElementById('event-audio').play()")
            wait("document.getElementById('event-audio').currentTime>0")
            evaluate("document.getElementById('event-audio').pause();document.getElementById('event-audio').currentTime=1")
            wait("Math.abs(document.getElementById('event-audio').currentTime-1)<.1")
            evaluate("document.getElementById('human-clearly_voiced').value='no';document.getElementById('human-clearly_voiced').dispatchEvent(new Event('change'));document.getElementById('save-judgment').click();document.getElementById('reveal').click()")
            assert evaluate("document.getElementById('human-f0_plausibility').value === '' && !document.getElementById('tone-continuous').disabled && document.getElementById('comparison').textContent.includes('연속 추적 F0')")
            evaluate("document.getElementById('tone-continuous').click()")
            wait("JSON.parse(localStorage.getItem(Object.keys(localStorage).find(k=>k.includes('milestone_5_7r')))).events.some(e=>e.reference_tone_usage.length>0)")
            checks["continuous_stages"] = "PASS: voicing first, requested F0 reveal, no inferred plausibility, exact reference frequency logged, native source playback/seek"
            evaluate("document.querySelectorAll('#human-questions select').forEach(s=>{if(s.id!=='human-clearly_voiced'){s.value=s.options[1].value;s.dispatchEvent(new Event('change'))}});document.getElementById('save-judgment').click()")
            assert evaluate("document.getElementById('progress').textContent.includes('검증 완료: 1 / 56')")
            disagreement = next(e for e in review["events"] if "f0_disagreement" in e["categories"])
            evaluate(f"document.getElementById('event').value={json.dumps(disagreement['event_id'])};document.getElementById('event').dispatchEvent(new Event('change'))")
            evaluate("document.getElementById('human-clearly_voiced').value='clearly';document.getElementById('human-clearly_voiced').dispatchEvent(new Event('change'));document.getElementById('save-judgment').click();document.getElementById('reveal').click()")
            assert evaluate("document.getElementById('comparison').textContent.includes('추정값 A:') && !document.getElementById('comparison').textContent.includes('기존 구간별') && !document.getElementById('comparison').textContent.includes('연속 추적') && !document.getElementById('tone-A').disabled && !document.getElementById('tone-B').disabled")
            screenshot = rpc("Page.captureScreenshot",{"format":"png","captureBeyondViewport":False})
            (ROOT/"data/validation/milestone_5_7r_korean_preview.png").write_bytes(base64.b64decode(screenshot["data"]))
            evaluate("document.querySelectorAll('#human-questions select').forEach(s=>{if(s.id!=='human-clearly_voiced'){s.value=s.options[1].value;s.dispatchEvent(new Event('change'))}});document.getElementById('save-judgment').click();document.getElementById('reveal').click()")
            assert evaluate("document.getElementById('comparison').textContent.includes('A =')")
            checks["AB_stages"] = "PASS: anonymous values/tones after voicing; identities revealed only after judgment"
            rpc("Page.reload");wait(ready)
            assert evaluate("document.getElementById('progress').textContent.includes('검증 완료: 2 / 56')")
            downloads = Path(profile)/"downloads";downloads.mkdir()
            rpc("Browser.setDownloadBehavior",{"behavior":"allow","downloadPath":str(downloads)})
            evaluate("document.getElementById('export').click()")
            downloaded = downloads/"milestone_5_7r_annotations.json";deadline=time.monotonic()+15
            while not downloaded.is_file():
                if time.monotonic()>deadline:raise RuntimeError("Corrected annotation export missing")
                time.sleep(.1)
            export=json.loads(downloaded.read_text(encoding="utf-8"))
            from backend.human_validation_reset import validate_reset
            validate_reset(review,export)
            assert export["completed"]==2 and export["UI_language"]=="ko"
            assert all(e.get("note") != "OLD AUTOMATED CHECK ONLY" for e in export["events"])
            checks["export_and_persistence"] = "PASS: actual Korean/versioned staged export accepted by backend; progress restored; old responses absent"
            result={"milestone":"milestone_5_7r","human_listening":False,"production_changed":False,"checks":checks}
            (ROOT/"data/validation/milestone_5_7r_browser_validation.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
            print(json.dumps(result),flush=True);return
        if args.human_review:
            checks = {}
            assert evaluate("document.getElementById('metrics').textContent.includes('hidden') && document.getElementById('reveal').disabled && document.getElementById('preview-panel').hidden")
            checks["blind_default"] = "PASS: automatic answers/identities and caption preview unavailable before submission"
            wait("document.getElementById('event-audio').readyState>=2")
            evaluate("document.getElementById('event-audio').play()")
            wait("document.getElementById('event-audio').currentTime>0")
            evaluate("document.getElementById('event-audio').pause();document.getElementById('event-audio').currentTime=1")
            wait("Math.abs(document.getElementById('event-audio').currentTime-1)<.1")
            checks["native_audio"] = "PASS: real excerpt playback and seek"
            screenshot = rpc("Page.captureScreenshot",{"format":"png","captureBeyondViewport":False})
            (ROOT/"data/validation/milestone_5_7_blind_preview.png").write_bytes(base64.b64decode(screenshot["data"]))
            evaluate("document.getElementById('save-judgment').click()")
            assert evaluate("document.getElementById('annotation-status').textContent.includes('every applicable')")
            evaluate("document.querySelectorAll('#human-questions select').forEach(s=>{s.value=s.options[1].value;s.dispatchEvent(new Event('change'))});document.getElementById('note').value='AUTOMATED UI TEST ONLY; NOT HUMAN LISTENING';document.getElementById('note').dispatchEvent(new Event('input'))")
            assert evaluate("document.getElementById('progress').textContent.includes('Completed 0')")
            evaluate("document.getElementById('save-judgment').click()")
            assert evaluate("document.getElementById('progress').textContent.includes('Completed 1') && document.getElementById('metrics').textContent.includes('hidden')")
            evaluate("document.getElementById('reveal').click()")
            assert evaluate("document.getElementById('metrics').textContent.includes('legacy_f0_hz')")
            evaluate("document.getElementById('next').click()")
            assert evaluate("document.getElementById('human-position').textContent.includes('Event 2') && document.getElementById('metrics').textContent.includes('hidden')")
            rpc("Page.reload")
            wait("document.getElementById('validation-status')?.textContent.startsWith('Ready:')")
            assert evaluate("document.getElementById('progress').textContent.includes('Completed 1') && document.getElementById('human-position').textContent.includes('Event 2')")
            evaluate("document.getElementById('previous').click()")
            assert evaluate("document.getElementById('note').value.includes('AUTOMATED UI TEST')")
            checks["workflow"] = "PASS: draft autosave, submit, reveal, navigation and reload restore"
            downloads = Path(profile)/"downloads"; downloads.mkdir()
            rpc("Browser.setDownloadBehavior",{"behavior":"allow","downloadPath":str(downloads)})
            evaluate("document.getElementById('export').click()")
            downloaded = downloads/"milestone_5_7_annotations.json"; deadline = time.monotonic()+15
            while not downloaded.is_file():
                if time.monotonic()>deadline: raise RuntimeError("Human review export missing")
                time.sleep(.1)
            export = json.loads(downloaded.read_text(encoding="utf-8"))
            assert export["reviewer"] is None and export["completed"] == 1
            from backend.human_validation import validate_annotations
            review = json.loads((ROOT/"data/validation/milestone_5_7_review_set.json").read_text(encoding="utf-8"))
            assert len(validate_annotations(review,export)) == 1
            checks["export"] = "PASS: actual download accepted by backend schema; test answers remain confined to isolated profile"
            disagreement = next(e for e in review["events"] if "f0_disagreement" in e["categories"])
            evaluate(f"document.getElementById('event').value={json.dumps(disagreement['event_id'])};document.getElementById('event').dispatchEvent(new Event('change'))")
            assert evaluate("document.getElementById('comparison').textContent.includes('Estimate A:') && !document.getElementById('comparison').textContent.includes('legacy')")
            evaluate("document.getElementById('review-mode').value='diagnostic';document.getElementById('review-mode').dispatchEvent(new Event('change'))")
            assert evaluate("document.getElementById('comparison').textContent.includes('legacy')")
            checks["anonymous_AB_and_diagnostic"] = "PASS: stable anonymous estimates before submission, identified methods in diagnostic mode"
            evaluate("localStorage.clear()")
            result = {"milestone":"5.7","human_listening":False,"checks":checks,"production_changed":False}
            (ROOT/"data/validation/milestone_5_7_browser_validation.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
            print(json.dumps(result),flush=True)
            return
        result = {"status":evaluate("document.getElementById('validation-status').textContent"),"categories":evaluate("Array.from(document.getElementById('category').options,o=>o.value)"),"human_listening":False,"checks":{}}
        for category in ("new_pauses","f0_comparison","rms_top"):
            evaluate(f"document.getElementById('category').value={json.dumps(category)};document.getElementById('category').dispatchEvent(new Event('change'))")
            wait("document.getElementById('event-audio').readyState>=2")
            metrics = evaluate("JSON.parse(document.getElementById('metrics').textContent)")
            if category == "new_pauses":
                assert metrics["pause_comparison"]["new_label"] and not metrics["pause_comparison"]["old_label"]
                assert evaluate("document.querySelector('#comparison table').textContent.includes('New global')")
            if category == "f0_comparison":
                assert "f0_comparison" in metrics
                assert evaluate("document.querySelector('#comparison table').textContent.includes('Continuous')")
            if category == "rms_top": assert "rms_audit" in metrics
            evaluate("document.getElementById('event-audio').play()")
            wait("document.getElementById('event-audio').currentTime>0")
            evaluate("document.getElementById('event-audio').pause();document.getElementById('event-audio').currentTime=1")
            wait("Math.abs(document.getElementById('event-audio').currentTime-1)<.1")
            result["checks"][category] = "PASS: metrics, native WAV playback and seek"
        evaluate("document.getElementById('category').value='new_pauses';document.getElementById('category').dispatchEvent(new Event('change'));document.getElementById('preview-panel').open=true")
        wait("document.getElementById('prototype-preview').contentDocument?.getElementById('audio')?.readyState>=2")
        evaluate("document.getElementById('event-audio').currentTime=JSON.parse(document.getElementById('metrics').textContent).pause_comparison.start-parseFloat(document.getElementById('clip-context').textContent.split(' ')[1])+0.05;document.getElementById('event-audio').dispatchEvent(new Event('timeupdate'))")
        wait("document.getElementById('prototype-preview').contentDocument.querySelectorAll('.pause-marker').length>0")
        assert evaluate("document.getElementById('prototype-preview').contentDocument.getElementById('audio').paused")
        result["checks"]["production_preview"] = "PASS: corrected pause marker, synchronized source clock, no second audio"
        evaluate("document.getElementById('judgment').value='unsure';document.getElementById('note').value='AUTOMATED UI CHECK; not a human listening judgment';document.getElementById('save-judgment').click()")
        downloads = Path(profile)/"downloads"; downloads.mkdir()
        rpc("Browser.setDownloadBehavior",{"behavior":"allow","downloadPath":str(downloads)})
        evaluate("document.getElementById('export').click()")
        deadline = time.monotonic()+15
        downloaded = downloads/"validation_annotations.json"
        while not downloaded.is_file():
            if time.monotonic()>deadline: raise RuntimeError("Annotation download missing")
            time.sleep(.1)
        annotation = json.loads(downloaded.read_text(encoding="utf-8"))["annotations"][0]
        assert annotation["pause_comparison"]["new_label"]
        evaluate("localStorage.clear()")
        result["checks"]["annotation_export"] = "PASS: comparison included in actual JSON download; isolated test cache cleared"
        evaluate("document.getElementById('preview-panel').open=false;document.getElementById('category').value='f0_comparison';document.getElementById('category').dispatchEvent(new Event('change'))")
        screenshot = rpc("Page.captureScreenshot",{"format":"png","captureBeyondViewport":False})
        (ROOT/"data/validation/milestone_5_6_browser_preview.png").write_bytes(base64.b64decode(screenshot["data"]))
        (ROOT/"data/validation/milestone_5_6_browser_validation.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
        print(json.dumps(result),flush=True)
    finally:
        if connection: connection.close()
        process.terminate()
        try: process.wait(timeout=10)
        except subprocess.TimeoutExpired: process.kill();process.wait()
        server.shutdown();server.server_close()

if __name__ == "__main__": main()
