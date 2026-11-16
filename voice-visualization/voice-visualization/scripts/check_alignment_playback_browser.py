"""Real Chrome corrected-review checks; explicitly not human listening evidence."""
import base64
import json
import numpy as np
import soundfile as sf
from scipy.signal import correlate, resample_poly
from scripts.prepare_alignment_validation import ROOT, OUT, read, verify_production
from backend.alignment_playback import validate_review


def native_source_position(pcm,expected,sr,start):
    # Startup output blocks can contain drain/seek silence. Use multiple interior
    # probes; reject mismatched source positions instead of measuring that drain.
    reference=resample_poly(expected.mean(axis=1).astype('float64'),1,20)
    cumulative=np.concatenate(([0.],np.cumsum(reference**2)));probes=[]
    for seconds in (.35,.45,.55,.65,.75):
        offset=int(seconds*sr);raw=pcm[offset:offset+int(.12*sr)]
        if len(raw)<int(.12*sr) or np.max(abs(raw))<.003:continue
        probe=resample_poly(raw.astype('float64'),1,20)
        cross=correlate(reference,probe,mode='valid',method='fft')
        energy=cumulative[len(probe):]-cumulative[:-len(probe)]
        normalized=cross/np.sqrt(np.maximum(energy*np.sum(probe**2),1e-20));normalized[energy<np.sum(probe**2)*.05]=-1
        peak=int(np.argmax(normalized));found=peak*20/sr
        probes.append({'normalized_correlation':float(normalized[peak]),'source_position_error_seconds':found-(start+offset/sr),'probe_offset_seconds':offset/sr})
    reliable=[p for p in probes if p['normalized_correlation']>.8]
    return {'passed':len(reliable)>=2 and all(abs(p['source_position_error_seconds'])<.3 for p in reliable),'probes':probes}


def browser_check(rpc,evaluate,wait,base):
    manifest=read(OUT/'milestone_6_5_baseline_manifest.json');verify_production(manifest)
    review=read(OUT/'milestone_6_5r_review_set.json');old=read(OUT/'milestone_6_5_review_set.json')
    integrity=validate_review(review,read(ROOT/'data/processed/speech_full_timeline.json'),ROOT)
    rpc('Page.navigate',{'url':base+'/frontend/alignment.html?review=milestone_6_5'})
    wait("document.getElementById('alignment-status')?.textContent.includes('무효')")
    assert evaluate("Array.from(document.querySelectorAll('button')).every(b=>b.disabled)")
    old_key='vovi-alignment-6-5-'+old['dataset_id']
    evaluate(f"localStorage.setItem({json.dumps(old_key)},JSON.stringify({{version:'milestone_6_5',dataset_id:{json.dumps(old['dataset_id'])},position:21,drafts:{{{json.dumps(review['samples'][0]['word_id'])}:{{submitted:true,note:'OLD INVALID ANSWERS'}}}}}}))")
    url=base+'/frontend/alignment.html?review=milestone_6_5r&debug=1'
    rpc('Page.navigate',{'url':url})
    wait("document.getElementById('alignment-status')?.textContent.startsWith('새 음절 검증 준비 완료:') && document.getElementById('alignment-audio').readyState>=2")
    assert evaluate("document.getElementById('alignment-position').textContent==='1 / 50' && !document.querySelector('input:checked') && document.getElementById('alignment-note').value==='' && document.getElementById('alignment-status').textContent.includes('제출 0개')")
    assert evaluate("document.querySelectorAll('.alignment65-heard').length===3 && document.querySelectorAll('.alignment65-severity').length===12 && !document.querySelector('.alignment65-answer')")
    evaluate("document.getElementById('alignment-save').click()")
    assert evaluate("document.getElementById('alignment-status').textContent.includes('모든 재생 가능한 음절')")
    evaluate("document.querySelectorAll('.alignment65-heard').forEach(e=>{e.value='AUTOMATED SYNTHETIC OBSERVATION';e.dispatchEvent(new Event('input'))});document.querySelectorAll('.alignment65-severity[value=clear]').forEach(e=>{e.checked=true;e.dispatchEvent(new Event('change'))});document.getElementById('alignment-save').click()")
    assert evaluate("document.getElementById('alignment-status').textContent.includes('판단 제출됨')")
    rpc('Page.reload');wait("document.getElementById('alignment-status')?.textContent.startsWith('새 음절 검증 준비 완료:')")
    assert evaluate("document.getElementById('alignment-status').textContent.includes('제출 1개') && document.querySelectorAll('.alignment65-severity:checked').length===3")
    evaluate("let heard=document.querySelector('.alignment65-heard');heard.value+=' EDIT';heard.dispatchEvent(new Event('input'))")
    interval_key='vovi-alignment-6-5r-per-interval-v1-'+review['dataset_id']
    assert evaluate(f"!Object.values(JSON.parse(localStorage.getItem({json.dumps(interval_key)})).drafts)[0].submitted")
    evaluate(f"localStorage.removeItem({json.dumps(interval_key)})")
    rpc('Page.navigate',{'url':url});wait("document.getElementById('alignment-status')?.textContent.startsWith('새 음절 검증 준비 완료:') && document.getElementById('alignment-audio').readyState>=2")
    evaluate("""(()=>{let audio=document.getElementById('alignment-audio');window.auditContext=new AudioContext({sampleRate:44100});window.auditBlocks=[];window.auditRecording=false;
      window.auditNode=auditContext.createScriptProcessor(2048,2,1);window.auditSource=auditContext.createMediaElementSource(audio);
      auditSource.connect(auditNode);auditNode.connect(auditContext.destination);auditNode.onaudioprocess=e=>{if(auditRecording&&!audio.paused){let a=e.inputBuffer.getChannelData(0),b=e.inputBuffer.getChannelData(1),c=new Float32Array(a.length);for(let i=0;i<a.length;i++)c[i]=(a[i]+b[i])/2;auditBlocks.push(c)}};return auditContext.resume()})()""")
    category_indices={category:next(i for i,s in enumerate(review['samples']) if category in s['categories']) for category in review['category_counts']}
    indices=sorted(set(range(10))|set(category_indices.values()));position=0;observations=[]
    def playback(selector,a,b,cid):
        evaluate('window.alignment65LastPlayback=null')
        evaluate(f'document.querySelector({json.dumps(selector)}).click()')
        wait("window.alignment65LastPlayback!==null")
        actual=evaluate("(()=>{let a=document.getElementById('alignment-audio');return {...alignment65LastPlayback,currentTime:a.currentTime,source:a.currentSrc}})()")
        assert actual['canonical_id']==cid and actual['start']==a and actual['end']==b
        assert a-.001<=actual['currentTime']<=b+.1
        evaluate("document.getElementById('alignment-audio').pause()")
        return actual
    for index in indices:
        delta=index-position
        evaluate(f"for(let i=0;i<{abs(delta)};i++)document.getElementById('alignment-{'next' if delta>=0 else 'prev'}').click()")
        position=index;sample=review['samples'][index]
        wait("document.getElementById('alignment-audio').readyState>=2")
        assert evaluate("document.getElementById('alignment-word').textContent")==sample['text']
        assert evaluate("document.getElementById('alignment-audio').currentSrc").endswith('/'+sample['audio']['path'])
        # Decode the actual HTTP response in Chrome and compare every sample/channel
        # to the sample-exact clip. This detects wrong source/format/offset data.
        decoded=evaluate("""(async()=>{let response=await fetch(document.getElementById('alignment-audio').currentSrc);
          let ctx=new AudioContext({sampleRate:44100}),buffer=await ctx.decodeAudioData(await response.arrayBuffer());
          let a=new Float32Array(buffer.length*buffer.numberOfChannels);for(let c=0;c<buffer.numberOfChannels;c++){let b=buffer.getChannelData(c);for(let i=0;i<buffer.length;i++)a[i*buffer.numberOfChannels+c]=b[i]}
          let bytes=new Uint8Array(a.buffer),s='';for(let b of bytes)s+=String.fromCharCode(b);await ctx.close();return {sr:buffer.sampleRate,channels:buffer.numberOfChannels,pcm:btoa(s)}})()""")
        expected,sr=sf.read(ROOT/sample['audio']['path'],dtype='float32',always_2d=True)
        actual_pcm=np.frombuffer(base64.b64decode(decoded['pcm']),dtype='float32').reshape(-1,decoded['channels'])
        assert decoded['sr']==sr and np.array_equal(actual_pcm,expected)
        record={'index':index+1,'canonical_id':sample['canonical_id'],'text':sample['text'],'categories':sample['categories'],
                'chrome_decoded_source_samples':'PASS','context':playback('#alignment-context',sample['context_local_start'],sample['context_local_end'],sample['canonical_id']),
                'word':playback('#alignment-whole',sample['word_local_start'],sample['word_local_end'],sample['canonical_id']),
                'candidate':[],'accepted':[],'manual_listening':'NOT PERFORMED'}
        for kind,classname in [('candidate','alignment65-candidate-play'),('accepted','alignment65-accepted-play')]:
            unit=next((u for u in sample['units'] if u[kind+'_start'] is not None and (kind!='candidate' or u['alignment_status']!='aligned')),None)
            if unit is None and kind=='candidate':unit=next((u for u in sample['units'] if u['candidate_start'] is not None),None)
            if unit:
                record[kind].append(playback('.'+classname+'[data-unit-id="'+unit['unit_id']+'"]',unit[kind+'_local_start'],unit[kind+'_local_end'],sample['canonical_id']))
        # Inspect actual rendered samples after seeking, closing the hole in the
        # superseded test that checked only currentTime. Context is long enough
        # for an interior waveform probe even when a word/syllable is very short.
        evaluate("window.auditBlocks=[];window.auditRecording=true;document.getElementById('alignment-context').click()")
        wait("auditBlocks.length>4 && document.getElementById('alignment-audio').paused")
        captured=evaluate("(()=>{auditRecording=false;let n=auditBlocks.reduce((n,b)=>n+b.length,0),a=new Float32Array(n),p=0;for(let b of auditBlocks){a.set(b,p);p+=b.length}let s='';for(let b of new Uint8Array(a.buffer))s+=String.fromCharCode(b);return btoa(s)})()")
        pcm=np.frombuffer(base64.b64decode(captured),dtype='float32')
        native=native_source_position(pcm,expected,sr,sample['context_local_start'])
        np.savez_compressed(OUT/'milestone_6_5r_native_capture_latest.npz',capture=pcm,reference=expected,sample_rate=sr)
        assert native['passed'],('Native PCM source-position mismatch',sample['canonical_id'],native)
        record['native_context_pcm']={'status':'PASS','probes':native['probes'],
                                      'capture_latency_allowance_seconds':.3,'note':'ScriptProcessor capture latency allowance only; production alignment tolerance remains 80 ms.'}
        observations.append(record)
    assert evaluate("document.getElementById('alignment-diagnostics').closest('details').hidden")
    evaluate("document.getElementById('alignment-note').value='AUTOMATED TOOLING CHECK — NOT HUMAN LISTENING';document.getElementById('alignment-note').dispatchEvent(new Event('input'))")
    rpc('Page.reload');wait("document.getElementById('alignment-status')?.textContent.startsWith('새 음절 검증 준비 완료:')")
    assert evaluate("document.getElementById('alignment-note').value.includes('AUTOMATED TOOLING CHECK')")
    assert evaluate(f"localStorage.getItem({json.dumps(old_key)}).includes('OLD INVALID ANSWERS')")
    evaluate("window.playbackExport=null;const originalURL=URL.createObjectURL;URL.createObjectURL=blob=>{window.playbackExport=blob;return originalURL(blob)};HTMLAnchorElement.prototype.click=function(){window.playbackFilename=this.download};document.getElementById('alignment-export').click()")
    exported=evaluate("playbackExport.text().then(t=>JSON.parse(t))")
    assert exported['version']=='milestone_6_5r' and exported['completed']==0 and all(not e['submitted'] for e in exported['events'])
    assert exported['survey_version']=='per_interval_v1'
    assert evaluate("playbackFilename==='milestone_6_5r_interval_annotations.json'")
    rpc('Page.navigate',{'url':url+'&item=0'});wait("document.getElementById('alignment-position')?.textContent==='1 / 50' && document.getElementById('alignment-audio').readyState>=2")
    screenshot=rpc('Page.captureScreenshot',{'format':'png','captureBeyondViewport':False})
    (OUT/'milestone_6_5r_review_preview.png').write_bytes(base64.b64decode(screenshot['data']))
    evaluate(f"localStorage.removeItem({json.dumps('vovi-alignment-6-5r-per-interval-v1-'+review['dataset_id'])})")
    result={'version':'milestone_6_5r','tested_url':url,'passed':True,'structural_items_checked':integrity['checked'],'first_10_automated_browser_checks':'PASS',
            'category_automated_browser_checks':{category:{'item':index+1,'status':'PASS'} for category,index in category_indices.items()},
            'sample_exact_chrome_decode_and_requested_intervals':'PASS','native_rendered_pcm_source_position':'PASS','old_version_blocked':'PASS','new_storage_isolated':'PASS',
            'initial_completed':0,'initial_judgments_blank':True,'export_autosave':'PASS','events':observations,
            'first_10_manual_listening':'PENDING','category_manual_listening':'PENDING','human_annotations_written':False,
            'interpretation':'Automated source/sample and seek checks only. Does not prove that canonical transcript words are audible.'}
    (OUT/'milestone_6_5r_browser_validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    verify_production(manifest)
    print(json.dumps({k:v for k,v in result.items() if k!='events'},ensure_ascii=True),flush=True)
