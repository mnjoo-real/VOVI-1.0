"""Extract an ordered raw-VA time series from one real recording, without calibration.

Uses a local frozen model, explicit source-time trailing windows and a resumable
SQLite cache. No emoji assignment, human labels, threshold fitting or downloads.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
import sqlite3
import time

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def windows(frames, rate, window_seconds, hop_seconds):
    """Full trailing windows, plus one at EOF; no padded or invented early audio."""
    if frames <= 0 or rate <= 0 or not all(math.isfinite(v) and v > 0 for v in (window_seconds, hop_seconds)):
        raise ValueError('Audio length, rate and window/hop must be positive')
    width, hop = round(window_seconds*rate), round(hop_seconds*rate)
    if width < 1 or hop < 1:
        raise ValueError('Window/hop must contain at least one sample')
    if frames < width:
        return [(0, frames)]
    ends = list(range(width, frames+1, hop))
    if ends[-1] != frames:
        ends.append(frames)
    return [(end-width, end) for end in ends]


def save_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def export(output, rows, manifest, expected):
    with (output/'raw_va_windows.jsonl').open('w', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n')
    columns = ['window_id', 'start_seconds', 'end_seconds', 'duration_seconds', 'status',
               'valence', 'arousal', 'dominance', 'rms', 'inference_seconds', 'error']
    with (output/'raw_va_windows.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction='ignore')
        writer.writeheader(); writer.writerows(rows)
    counts = {status: sum(r['status'] == status for r in rows) for status in sorted({r['status'] for r in rows})}
    summary = dict(expected_windows=expected, processed_windows=len(rows),
                   complete=len(rows) == expected, status_counts=counts,
                   observed_until_seconds=max((r['end_seconds'] for r in rows), default=0),
                   audio_duration_seconds=manifest['duration_seconds'],
                   plotted_at='window END on source-audio clock; not inference arrival time',
                   coordinate_space='raw-audeering-regression; NOT survey-relative',
                   calibration_applied=False, human_va_evaluation=False,
                   overlapping_windows_are_not_independent=True)
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        summary['png_rendered'] = False
        print('PNG needs matplotlib; HTML/CSV export is available. Run --plot-only in a plotting environment.', flush=True)
    else:
        t = [r['end_seconds'] for r in rows]
        fig, axes = plt.subplots(3, 1, figsize=(15, 9), sharex=True)
        for ax, key in zip(axes[:2], ['valence', 'arousal']):
            ax.plot(t, [r[key] if r['status'] == 'ok' else float('nan') for r in rows], lw=.85)
            ax.set_ylabel(f'Raw {key}'); ax.grid(alpha=.2)
        axes[2].plot(t, [r['rms'] if r['rms'] is not None else float('nan') for r in rows], lw=.8, color='gray')
        axes[2].set(ylabel='Window RMS', xlabel='Source audio time (seconds; window end)')
        axes[2].grid(alpha=.2)
        axes[2].set_xlim(0, manifest['duration_seconds'])
        fig.suptitle(f'{Path(manifest["audio_path"]).name}: frozen raw VA\n'
                     f'{manifest["window_seconds"]:g}s trailing window / {manifest["hop_seconds"]:g}s hop; '
                     'no clipping, calibration or emotion labels')
        fig.tight_layout(); fig.savefig(output/'raw_va_time.png', dpi=140); plt.close(fig)
        summary['png_rendered'] = True
    save_json(output/'summary.json', summary)
    # Standalone, dependency-free visualization with audio seeking. The MP3 header
    # is respected by browser sniffing even when the original extension is .wav.
    import os
    audio_url = Path(os.path.relpath(manifest['audio_path'], output)).as_posix()
    payload = json.dumps({'rows': rows, 'duration': manifest['duration_seconds'], 'summary': summary},
                         ensure_ascii=True, allow_nan=False).replace('<', '\\u003c')
    html = '''<!doctype html><html lang="ko"><meta charset="utf-8"><title>Raw VA timeline</title>
<style>body{font:16px system-ui;margin:24px;background:#fafafa;color:#222}canvas{width:100%;height:540px;background:white;border:1px solid #ddd}audio{width:100%}p{line-height:1.6}#readout{font-variant-numeric:tabular-nums}</style>
<h1>Raw VA timeline</h1><p>실제 녹음의 원시 모델 예측입니다. 설문 좌표 보정·감정 정답·emoji 선택을 적용하지 않았습니다.
그래프를 클릭하면 해당 음성 시각으로 이동합니다. 점의 시간은 분석 창의 끝이며, 서로 겹친 창은 독립 표본이 아닙니다.</p>
<audio id="audio" controls preload="metadata"></audio><p id="readout"></p><canvas id="plot"></canvas>
<p>위: Valence · 가운데: Arousal · 아래: RMS. 축 범위는 관측된 값으로 정하며 0~1로 자르지 않습니다.
낮은 RMS나 음성 외 소리에서도 모델 값이 나올 수 있으므로 직접 청취해 해석하세요.</p>
<script>const data=PAYLOAD;const audio=document.getElementById('audio');audio.src=AUDIO_URL;
const canvas=document.getElementById('plot'),readout=document.getElementById('readout');
function draw(){const rect=canvas.getBoundingClientRect(),dpr=window.devicePixelRatio||1;
canvas.width=Math.round(rect.width*dpr);canvas.height=540*dpr;const c=canvas.getContext('2d');c.scale(dpr,dpr);
const W=rect.width,H=540,L=76,R=20,T=28,B=32,pw=W-L-R,ph=(H-T-B)/3;const keys=['valence','arousal','rms'];
c.font='12px system-ui';keys.forEach((key,i)=>{const valid=data.rows.filter(r=>Number.isFinite(r[key])&&(key==='rms'||r.status==='ok'));
let lo=Math.min(...valid.map(r=>r[key])),hi=Math.max(...valid.map(r=>r[key]));if(!valid.length){lo=0;hi=1;}if(hi===lo)hi=lo+1;
const pad=(hi-lo)*.08;lo-=pad;hi+=pad;const y=v=>T+i*ph+10+(hi-v)/(hi-lo)*(ph-30);
c.fillStyle='#222';c.fillText(key,L,T+i*ph);for(let k=0;k<4;k++){const v=lo+(hi-lo)*k/3;c.strokeStyle='#eee';c.beginPath();c.moveTo(L,y(v));c.lineTo(W-R,y(v));c.stroke();c.fillText(v.toFixed(3),8,y(v)+4);}
c.strokeStyle=['#2c69b0','#d85d37','#888'][i];c.beginPath();let connected=false;for(const r of data.rows){
if(!Number.isFinite(r[key])||(key!=='rms'&&r.status!=='ok')){connected=false;continue;}const x=L+r.end_seconds/data.duration*pw;
if(connected)c.lineTo(x,y(r[key]));else c.moveTo(x,y(r[key]));connected=true;}c.stroke();});
for(let t=0;t<=data.duration;t+=Math.max(1,Math.ceil(data.duration/10))){const x=L+t/data.duration*pw;c.fillStyle='#444';c.fillText(t+'s',x-8,H-6);}
const x=L+audio.currentTime/data.duration*pw;c.strokeStyle='#111';c.beginPath();c.moveTo(x,T);c.lineTo(x,H-B);c.stroke();
const near=data.rows.reduce((a,r)=>Math.abs(r.end_seconds-audio.currentTime)<Math.abs(a.end_seconds-audio.currentTime)?r:a,data.rows[0]);
readout.textContent=`Audio ${audio.currentTime.toFixed(2)}s / ${data.duration.toFixed(2)}s · `+(near?`window ${near.start_seconds.toFixed(2)}–${near.end_seconds.toFixed(2)}s · V=${near.valence?.toFixed(3)??'N/A'} A=${near.arousal?.toFixed(3)??'N/A'} · ${near.status}`:'no predictions');}
canvas.onclick=e=>{const rect=canvas.getBoundingClientRect();audio.currentTime=Math.max(0,Math.min(data.duration,(e.clientX-rect.left-76)/(rect.width-96)*data.duration));draw();};
audio.addEventListener('timeupdate',draw);window.addEventListener('resize',draw);draw();</script></html>'''
    (output/'raw_va_time.html').write_text(html.replace('PAYLOAD', payload).replace('AUDIO_URL', json.dumps(audio_url)), encoding='utf-8')
    return summary


def main():
    import sys
    sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audio', type=Path, default=ROOT/'data/audio/speech_full.wav')
    parser.add_argument('--output', type=Path, default=Path(__file__).parent/'results/speech-full-va')
    parser.add_argument('--model-info', type=Path, default=Path(__file__).parent/'results/cpu-pilot/model_snapshot.json')
    parser.add_argument('--window', type=float, default=3.)
    parser.add_argument('--hop', type=float, default=1.)
    parser.add_argument('--device', choices=['cpu', 'cuda', 'auto'], default='cpu')
    parser.add_argument('--threads', type=int, default=12)
    parser.add_argument('--until', type=float, help='Preview only windows ending at/before this time; resumable')
    parser.add_argument('--plot-only', action='store_true')
    args = parser.parse_args()
    if args.until is not None and (not math.isfinite(args.until) or args.until <= 0):
        raise ValueError('--until must be positive')
    if args.threads < 1:
        raise ValueError('--threads must be positive')
    if args.plot_only:
        manifest = json.loads((args.output/'manifest.json').read_text(encoding='utf-8'))
        database = sqlite3.connect((args.output/'temporal_va_cache.sqlite').resolve().as_uri()+'?mode=ro', uri=True)
        cached = {end: json.loads(payload) for end, payload in database.execute('SELECT end_frame,payload FROM predictions')}
        database.close()
        plan = windows(manifest['resampled_frames'], 16000, manifest['window_seconds'], manifest['hop_seconds'])
        rows = [cached[end] for start, end in plan if end in cached and (args.until is None or end/16000 <= args.until)]
        print(json.dumps(export(args.output, rows, manifest, len(plan)), indent=2), flush=True)
        return
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    import torch
    from extract_va import load_model, MODEL

    args.output.mkdir(parents=True, exist_ok=True)
    info = json.loads(args.model_info.read_text(encoding='utf-8'))
    if info['model_id'] != MODEL:
        raise ValueError('Unexpected local model')
    model_dir = Path(info['snapshot'])
    model_hashes = {name: digest(model_dir/name) for name in ['config.json', 'preprocessor_config.json', 'model.safetensors']}
    print('Decoding actual audio format (not filename extension)...', flush=True)
    # Mono decode in blocks avoids retaining the complete stereo signal.
    with sf.SoundFile(str(args.audio)) as audio_file:
        rate, channels, actual_format = audio_file.samplerate, audio_file.channels, audio_file.format
        pieces = [block.mean(axis=1) for block in audio_file.blocks(blocksize=rate*30, dtype='float32', always_2d=True)]
    audio = np.concatenate(pieces); del pieces
    if not np.isfinite(audio).all():
        raise ValueError('Audio contains nonfinite samples')
    original_frames = len(audio)
    divisor = math.gcd(rate, 16000)
    if rate != 16000:
        audio = resample_poly(audio, 16000//divisor, rate//divisor).astype('float32')
    plan = windows(len(audio), 16000, args.window, args.hop)
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    identity = dict(audio_path=str(args.audio.resolve()), audio_sha256=digest(args.audio),
                    source_format=actual_format, source_rate=rate, source_channels=channels,
                    decoded_source_frames=original_frames, duration_seconds=original_frames/rate,
                    resampled_frames=len(audio), model_id=MODEL, model_revision=info['revision'],
                    model_file_sha256=model_hashes, window_seconds=args.window, hop_seconds=args.hop,
                    sample_rate=16000, preprocessing='mono mean; whole-recording resample_poly; official window normalization',
                    time_convention='trailing-window end on source audio clock', dtype='float32',
                    output_order=['arousal', 'dominance', 'valence'], torch=torch.__version__,
                    script_sha256=digest(__file__), extractor_sha256=digest(Path(__file__).with_name('extract_va.py')))
    manifest_path = args.output/'manifest.json'
    if manifest_path.exists():
        prior = json.loads(manifest_path.read_text(encoding='utf-8'))
        if prior['identity'] != identity:
            raise ValueError('Resume identity mismatch; choose another output directory')
    manifest = {**identity, 'identity': identity, 'device': device, 'training': False, 'calibration_applied': False}
    save_json(manifest_path, manifest)
    database = sqlite3.connect(args.output/'temporal_va_cache.sqlite')
    database.execute('CREATE TABLE IF NOT EXISTS predictions (end_frame INTEGER PRIMARY KEY, payload TEXT NOT NULL)')
    cached = {end: json.loads(payload) for end, payload in database.execute('SELECT end_frame,payload FROM predictions')}
    todo = [(start, end) for start, end in plan if (args.until is None or end/16000 <= args.until)
            and (end not in cached or cached[end]['status'] == 'error')]
    print(f'Audio: {original_frames/rate:.2f}s; {len(plan)} planned windows; {len(todo)} to infer on {device}', flush=True)
    if todo and not args.plot_only:
        torch.set_num_threads(args.threads)
        torch.set_num_interop_threads(1)
        model, processor = load_model(model_dir, device)
        for index, (start, end) in enumerate(todo, 1):
            began = time.perf_counter(); chunk = audio[start:end]
            rms = float(np.sqrt(np.mean(chunk.astype('float64')**2)))
            row = dict(window_id=f'end_{end}', start_seconds=start/16000, end_seconds=end/16000,
                       duration_seconds=(end-start)/16000, status='ok', valence=None, arousal=None,
                       dominance=None, rms=rms, inference_seconds=None, error=None)
            if not np.any(chunk):
                row['status'] = 'exact_silence'
            else:
                try:
                    values = processor(chunk, sampling_rate=16000, return_tensors='pt').input_values.to(device)
                    if device == 'cuda': torch.cuda.synchronize()
                    inference_start = time.perf_counter()
                    with torch.inference_mode():
                        scores = model(values)[0].float().cpu().tolist()
                    row['inference_seconds'] = time.perf_counter()-inference_start
                    if len(scores) != 3 or not all(math.isfinite(s) for s in scores):
                        raise ValueError('Invalid regression scores')
                    row.update(arousal=scores[0], dominance=scores[1], valence=scores[2])
                except Exception as error:
                    row.update(status='error', error=str(error))
            row['processing_seconds'] = time.perf_counter()-began
            database.execute('INSERT OR REPLACE INTO predictions VALUES (?,?)', (end, json.dumps(row, allow_nan=False)))
            database.commit(); cached[end] = row
            if index == 1 or index % 25 == 0 or index == len(todo):
                print(f'{index}/{len(todo)}: source end {end/16000:.1f}s, {row["status"]}, {row["processing_seconds"]:.2f}s/window', flush=True)
    rows = [cached[end] for start, end in plan if end in cached and (args.until is None or end/16000 <= args.until)]
    database.close()
    summary = export(args.output, rows, manifest, len(plan))
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
