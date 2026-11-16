"""Capture native Chrome playback PCM for a source-position integrity audit."""
import base64
import json
import numpy as np
import soundfile as sf
from scipy.signal import correlate
from scripts.prepare_alignment_validation import ROOT, OUT


def browser_audit(rpc,evaluate,wait,base):
    review=json.loads((OUT/'milestone_6_5_review_set.json').read_text(encoding='utf8'))
    sample=review['samples'][0]
    rpc('Page.navigate',{'url':base+'/frontend/alignment.html?review=milestone_6_5'})
    wait("document.getElementById('alignment-audio')?.readyState>=2 && document.getElementById('alignment-word')?.textContent.length>0")
    # Capture the media decoder output, not just audio.currentTime (the old test).
    evaluate("""(()=>{const audio=document.getElementById('alignment-audio');window.auditContext=new AudioContext({sampleRate:44100});
    window.auditBlocks=[];window.auditNode=auditContext.createScriptProcessor(4096,2,1);
    window.auditSource=auditContext.createMediaElementSource(audio);auditSource.connect(auditNode);auditNode.connect(auditContext.destination);
    auditNode.onaudioprocess=e=>{if(!audio.paused){let a=e.inputBuffer.getChannelData(0),b=e.inputBuffer.getChannelData(1);let c=new Float32Array(a.length);for(let i=0;i<a.length;i++)c[i]=(a[i]+b[i])/2;auditBlocks.push(c)}};
    return auditContext.resume()})()""")
    observations=[]
    source,sr=sf.read(ROOT/'data/audio/speech_full.wav',dtype='float32',always_2d=True)
    source=source.mean(axis=1)
    for button,start,end in [('alignment-context',sample['context_start'],sample['context_end']),('alignment-whole',sample['start'],sample['end'])]:
        evaluate('window.auditBlocks=[];document.getElementById('+json.dumps(button)+').click()')
        wait("auditBlocks.length>2 && document.getElementById('alignment-audio').paused")
        capture=evaluate("(()=>{let n=auditBlocks.reduce((n,b)=>n+b.length,0),a=new Float32Array(n),p=0;for(let b of auditBlocks){a.set(b,p);p+=b.length}let bytes=new Uint8Array(a.buffer),s='';for(let b of bytes)s+=String.fromCharCode(b);return {pcm:btoa(s),sr:auditContext.sampleRate,currentTime:document.getElementById('alignment-audio').currentTime,source:document.getElementById('alignment-audio').currentSrc}})()")
        pcm=np.frombuffer(base64.b64decode(capture.pop('pcm')),dtype=np.float32)
        # Take a non-silent interior segment, then find its source sample position.
        active=np.flatnonzero(abs(pcm)>.003)
        if not len(active):raise ValueError('No non-silent browser PCM was captured')
        offset=int(active[0]);probe=pcm[offset:offset+int(.25*sr)]
        if capture['sr']!=sr:raise ValueError('Audit sample rates differ')
        stride=4
        reference=source[::stride].astype('float64');target=probe[::stride].astype('float64')
        correlation=correlate(reference,target,mode='valid',method='fft')
        cumulative=np.concatenate(([0.],np.cumsum(reference.astype('float64')**2)))
        energy=cumulative[len(target):]-cumulative[:-len(target)]
        normalized=correlation/np.sqrt(np.maximum(energy*np.sum(target.astype('float64')**2),1e-20))
        normalized[energy < np.sum(target**2)*.05] = -1
        peak=int(np.argmax(normalized));found=peak*stride/sr
        expected=start+offset/sr
        observations.append({'button':button,'requested_start':start,'requested_end':end,'captured_source_position':found,
                             'probe_offset_seconds':offset/sr,'expected_source_position':expected,'source_position_error_seconds':found-expected,
                             'normalized_correlation':float(normalized[peak]),**capture})
    result={'review_event_id':sample['word_id'],'canonical_id':sample['word_id'],'text':sample['text'],
            'word_start':sample['start'],'word_end':sample['end'],'context_start':sample['context_start'],'context_end':sample['context_end'],
            'candidate_intervals':[{k:u[k] for k in ('unit_id','candidate_start','candidate_end','accepted_start','accepted_end')} for u in sample['units']],
            'audio_header':'ID3 MPEG Layer III, despite .wav extension','observations':observations,
            'bug_reproduced':any(abs(o['source_position_error_seconds'])>.5 for o in observations),'method':'Native Chrome PCM cross-correlation with decoded unchanged source; not human listening'}
    (OUT/'milestone_6_5_playback_reproduction.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps(result,ensure_ascii=True),flush=True)
