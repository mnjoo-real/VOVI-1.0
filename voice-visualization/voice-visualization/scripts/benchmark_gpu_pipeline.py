"""Actual-model STT + alignment + SER/NLP benchmark with simulated audio arrivals.

Runs in the selected runtime; never labels local CPU output as a T4 result.
Recorded PCM exercises LiveSession, not a networked microphone or browser.
"""
import argparse
from dataclasses import asdict, replace
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
import time

# The existing CTC provider requests deterministic torch kernels. CUDA matrix
# multiplication needs this set before the separate benchmark process starts GPU.
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np


def queue_step(arrival, processing, available, duration):
    """Single serialized worker. Latencies use source arrival time, not fast replay."""
    begin = max(arrival,available)
    finish = begin+processing
    return dict(start=begin,finish=finish,wait=max(0,begin-arrival),
                queued_audio_seconds=max(0,min(duration,finish)-arrival))


def statistics(values):
    return dict(count=len(values),median=float(np.median(values)) if values else None,
        p95=float(np.quantile(values,.95)) if values else None,max=max(values) if values else None)


def event_latency_summary(event, response_finish):
    """Return latency landmarks on the source-audio clock.

    ``response_finish`` is a simulated wall-clock finish time: source PCM arrives
    at its original pace and a single backend processes requests serially.  This
    intentionally measures backend scheduling/inference, not a browser or a
    physical microphone round trip.
    """
    words = event.get('words', [])
    last_word_end = max((word.get('end', event['end']) for word in words), default=event['end'])
    return dict(
        response_after_event_end_seconds=max(0., response_finish-event['end']),
        response_after_last_word_seconds=max(0., response_finish-last_word_end),
        source_event_end_seconds=event['end'],
        source_last_word_end_seconds=last_word_end,
    )


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audio',default='data/audio/korean_sample.wav')
    parser.add_argument('--seconds',type=float,default=60)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    parser.add_argument('--require-t4',action='store_true')
    parser.add_argument('--model',default='data/models/faster-whisper-base')
    parser.add_argument('--output',default='data/validation/t4_pipeline_report.json')
    args=parser.parse_args()
    output=ROOT/args.output
    output.parent.mkdir(parents=True,exist_ok=True)
    report=dict(status='NOT_RUN',scope='recorded PCM, virtual 0.5s arrivals, serialized backend; no local microphone transport',
                requested_device=args.device,accuracy_verified=False,browser_network_latency_verified=False)
    def save():
        output.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    try:
        import torch
        import ctranslate2
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        report['environment']=dict(gpu=gpu,torch_cuda=torch.cuda.is_available(),
            ctranslate2_cuda_devices=ctranslate2.get_cuda_device_count(),
            torch=version('torch'),transformers=version('transformers'),
            faster_whisper=version('faster-whisper'),ctranslate2=version('ctranslate2'),
            torch_cuda_version=torch.version.cuda,cudnn_version=torch.backends.cudnn.version())
        if args.require_t4 and (not gpu or 'T4' not in gpu):
            raise RuntimeError('Expected a T4 GPU; observed '+str(gpu))
        if args.device=='cuda' and (not torch.cuda.is_available() or ctranslate2.get_cuda_device_count()<1):
            raise RuntimeError('Both torch and CTranslate2 must see CUDA; no CPU fallback')
        from backend.audio_features import load_audio
        from backend.live import LiveConfig,Models,LiveSession,RATE
        from backend.emotion import EmotionConfig
        samples=load_audio(ROOT/args.audio,RATE).waveform[:round(args.seconds*RATE)]
        if len(samples)<RATE:
            raise ValueError('At least one second of real audio is required')
        duration=len(samples)/RATE
        config=replace(LiveConfig.load(),stt_model=args.model,emotion_enabled=True,
            stt_device=args.device,stt_compute_type='float16' if args.device=='cuda' else 'int8',
            alignment_device=args.device)
        report['config']=asdict(config)
        report['audio']=dict(name=Path(args.audio).name,seconds=duration,requested_seconds=args.seconds,
                            requested_duration_available=duration>=args.seconds-.001)
        def sync():
            if args.device=='cuda': torch.cuda.synchronize()
        began=time.perf_counter()
        models=Models(config)
        models.prepare_emotion(replace(EmotionConfig.load(),device=args.device,profile_stages=True))
        if models.provider is None:
            raise RuntimeError('Syllable alignment unavailable: '+str(models.alignment_error))
        if models.emotion is None:
            raise RuntimeError('Selected emotion provider unavailable: '+str(models.emotion_error))
        report['model_load_seconds']=time.perf_counter()-began
        devices=dict(stt=models.stt.device,alignment=str(next(models.provider.model.parameters()).device),
            ser=str(next(models.emotion.encoder.parameters()).device))
        if hasattr(models.emotion,'text_encoder'):
            devices['nlp']=str(next(models.emotion.text_encoder.parameters()).device)
            devices['fusion']=str(next(models.emotion.fusion_head.parameters()).device)
        else:
            devices['ser_head']=str(next(models.emotion.head.parameters()).device)
        report['observed_devices']=devices
        if args.device=='cuda' and not all(device.startswith('cuda') for device in devices.values()):
            raise RuntimeError('A requested GPU component is still on CPU: '+str(devices))
        report['emotion_metadata']=models.emotion.metadata
        print('Observed devices: '+json.dumps(devices),flush=True)
        # One discarded session warms every production stage and leaves measured
        # normalization/utterance counters fresh. Load/warmup cost is explicit.
        began=time.perf_counter()
        warm=LiveSession(models,config)
        size=round(config.chunk_seconds*RATE)
        warm_audio=samples[:min(len(samples),RATE*8)]
        for index,start in enumerate(range(0,len(warm_audio),size)):
            warm.feed(warm_audio[start:start+size],index)
        warm.feed(np.empty(0,dtype='f4'),warm.sequence,True)
        sync()
        report['warmup_seconds']=time.perf_counter()-began
        if args.device=='cuda': torch.cuda.reset_peak_memory_stats()
        session=LiveSession(models,config)
        results=[]; available=0.; waits=[]; queues=[]; processing_total=0.
        partial_latencies=[]; final_endpoint_latencies=[]; final_speech_latencies=[]; emotion_times=[]
        stage_values={name:[] for name in ('asr_ms','alignment_ms','acoustic_mapping_ms','ser_ms','ser_head_ms','nlp_ms','fusion_ms')}
        began=time.perf_counter()
        def process(audio,sequence,arrival,final=False):
            nonlocal available,processing_total
            sync(); start=time.perf_counter()
            data=session.feed(audio,sequence,final)
            sync(); elapsed=time.perf_counter()-start
            processing_total+=elapsed
            schedule=queue_step(arrival,elapsed,available,duration)
            available=schedule['finish']; waits.append(schedule['wait']); queues.append(schedule['queued_audio_seconds'])
            event_latencies=[]
            for event in data['events']:
                latency = event_latency_summary(event, schedule['finish'])
                event_latencies.append(dict(id=event['id'], revision=event['revision'], final=event['final'], **latency))
                if not event['final']:
                    partial_latencies.append(latency['response_after_event_end_seconds'])
                    continue
                final_endpoint_latencies.append(latency['response_after_event_end_seconds'])
                final_speech_latencies.append(latency['response_after_last_word_seconds'])
                if event.get('text'):
                    emotion=event.get('emotion',{})
                    if emotion.get('status') not in ('accepted','uncertain'):
                        if emotion.get('reason') not in ('utterance_too_short','silence'):
                            raise RuntimeError('Final utterance did not complete emotion inference: '+str(emotion))
                    else:
                        emotion_times.append(emotion['processing_ms'])
                    stages={**event.get('metrics',{}),**emotion.get('stage_metrics',{})}
                    for key in stage_values:
                        if key in stages: stage_values[key].append(stages[key])
            results.append(dict(arrival_seconds=arrival,schedule=schedule,wall_processing_ms=elapsed*1000,
                                event_latencies=event_latencies,response=data))
            if data['events']:
                print(f'At {arrival:.1f}s: {elapsed*1000:.0f}ms; waiting={schedule["wait"]:.2f}s; events={len(data["events"])}',flush=True)
        for sequence,start in enumerate(range(0,len(samples),size)):
            chunk=samples[start:start+size]
            process(chunk,sequence,(start+len(chunk))/RATE)
        process(np.empty(0,dtype='f4'),session.sequence,duration,True)
        finals=[e for row in results for e in row['response']['events'] if e['final'] and e['text']]
        if not finals:
            raise RuntimeError('No nonempty finalized ASR utterances; cannot verify the pipeline')
        if not emotion_times:
            raise RuntimeError('No completed emotion inference; cannot verify the pipeline')
        words=[w for e in finals for w in e['words']]
        report['final_caption_emotions'] = [dict(id=e['id'],text=e['text'],start=e['start'],end=e['end'],
            emotion=e.get('emotion')) for e in finals]
        report.update(status='PASS',run_wall_seconds=time.perf_counter()-began,
            processing_seconds=processing_total,realtime_factor=processing_total/duration,
            simulated_queue_seconds=statistics(queues),simulated_chunk_wait_seconds=statistics(waits),
            partial_response_latency_seconds=statistics(partial_latencies),
            final_response_after_endpoint_seconds=statistics(final_endpoint_latencies),
            final_response_after_last_word_seconds=statistics(final_speech_latencies),
            final_drain_seconds=max(0,available-duration),stage_ms={k:statistics(v) for k,v in stage_values.items()},
            emotion_ms=statistics(emotion_times),final_utterances=len(finals),words=len(words),
            syllable_words=sum(w.get('granularity')=='syllable' for w in words),results=results)
        report['backend_keeps_up_in_this_recording']=bool(processing_total/duration<1 and max(queues)<12)
        report['full_realtime_acceptance']=False
        report['latency_contract']=dict(
            arrival_clock='Each PCM chunk arrives at the end of its source-audio interval, at real-time pace.',
            worker='One serialized LiveSession backend; queue wait is included in every response latency.',
            partial='Response finish minus the partial event source end.',
            final_after_endpoint='Response finish minus the final event source end; excludes no queued work after the endpoint.',
            final_after_last_word='Response finish minus the final caption last-word end; includes endpoint silence, queue wait, and backend inference.',
            excluded='Microphone capture, browser/iframe transport, browser painting, Wi-Fi, ESP32 transport, and OLED scanout are not measured.'
        )
        report['limitations']=['Recorded input with virtual arrivals; not a physical microphone or network round trip',
            'Browser caption presentation and hardware display delay are excluded',
            'STT and emotion ground-truth quality have not been judged',
            'Peak memory covers torch; CTranslate2 allocations are reported by nvidia-smi instead']
        if args.device=='cuda':
            report['torch_peak_allocated_mb']=torch.cuda.max_memory_allocated()/1024**2
            import subprocess
            report['nvidia_smi']=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.used,memory.total,utilization.gpu','--format=csv,noheader'],text=True).strip()
        save()
        print(json.dumps({k:report[k] for k in (
            'status','realtime_factor','backend_keeps_up_in_this_recording','final_drain_seconds',
            'partial_response_latency_seconds','final_response_after_endpoint_seconds',
            'final_response_after_last_word_seconds','stage_ms'
        )},indent=2),flush=True)
    except Exception as error:
        report.update(status='FAILED',error=str(error),full_realtime_acceptance=False)
        save()
        raise


if __name__=='__main__': main()
