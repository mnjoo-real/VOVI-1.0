"""GPU preprocessing of saved MP4s into a persistent, display-only VOVI collection.

Reuses benchmark_gpu_pipeline.py / LiveSession for STT, accepted syllable features
and trained SER. This is offline execution of the existing live adaptation,
not the canonical whole-video-statistics offline research pipeline.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import wave

ROOT = Path(__file__).resolve().parents[1]
VERSION = 'video-replay-v1'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def save_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def finalized_events(report):
    if report.get('status') != 'PASS':
        raise ValueError('GPU analysis did not PASS; incomplete output cannot be published')
    latest = {}
    for row in report['results']:
        for event in row['response']['events']:
            if event.get('final') and event.get('text'):
                latest[event['id']] = event
    events = sorted(latest.values(), key=lambda e: e['words'][0]['start'] if e['words'] else e['start'])
    if not events:
        raise ValueError('No finalized captions in the analysis')
    return events


def completed(folder, fingerprint):
    try:
        data = json.loads((folder/'complete.json').read_text(encoding='utf-8'))
        if data.get('fingerprint') != fingerprint:
            return False
        return all((folder/name).is_file() and (folder/name).stat().st_size > 0
                   for name in ['video.mp4', 'audio.mp3', 'events.json', 'report.json'])
    except (OSError, ValueError):
        return False


def save_va_track(folder):
    """Export genuine frozen-model VA already stored in finalized SER events.

    This is full-utterance regression, not SER-probability conversion and not a
    sliding-window or frame-level estimate. No additional model call is needed.
    """
    saved = json.loads((folder/'events.json').read_text(encoding='utf-8'))
    rows = []
    for event in saved['events']:
        emotion = event.get('emotion') or {}
        raw = emotion.get('raw_va') or {}
        start = event['words'][0]['start'] if event.get('words') else event['start']
        end = event['words'][-1]['end'] if event.get('words') else event['end']
        valid = all(isinstance(raw.get(key), (int, float)) and math.isfinite(raw[key])
                    for key in ['valence', 'arousal'])
        rows.append(dict(event_id=event['id'], start_seconds=start, end_seconds=end,
            status='ok' if valid else 'unavailable',
            valence=raw.get('valence') if valid else None,
            arousal=raw.get('arousal') if valid else None,
            dominance=raw.get('dominance') if valid else None,
            coordinate_space=raw.get('coordinate_space'),
            reason=None if valid else emotion.get('reason', 'raw_va_not_saved'),
            emotion_status=emotion.get('status')))
    rows.sort(key=lambda row: row['start_seconds'])
    save_json(folder/'va.json', dict(version='video-va-v1', granularity='finalized_utterance',
        source='Frozen audEERING regression head already evaluated by EmbeddingSER',
        interpretation='Raw uncalibrated model output; not survey VA, not seven-class probabilities',
        display_policy='Show throughout saved utterance interval; offline simulation, not causal VA inference',
        observations=rows))


def ffmpeg(*args):
    command = ['ffmpeg', '-hide_banner', '-loglevel', 'warning', '-nostdin', '-y',
               '-stats_period', '5', '-progress', 'pipe:1', *map(str, args)]
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, bufsize=1) as process:
        try:
            for line in process.stdout:
                if line.startswith('out_time='):
                    print('  media time:', line.strip().split('=', 1)[1], flush=True)
                elif '=' not in line:
                    print(line, end='', flush=True)
            if process.wait():
                raise subprocess.CalledProcessError(process.returncode, command)
        except BaseException:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
            raise


def install_player(output):
    for name in ['video-replay.html', 'video-replay.js', 'live-core.js', 'emoji-catalog.js', 'emotion.js']:
        shutil.copy2(ROOT/'frontend'/name, output/('index.html' if name.endswith('.html') else name))
    shutil.copytree(ROOT/'frontend/assets/twemoji-14.0.2', output/'assets/twemoji-14.0.2', dirs_exist_ok=True)


def pipeline_digest(language):
    digest = hashlib.sha256((VERSION+language).encode())
    paths = sorted((ROOT/'backend').glob('*.py')) + sorted((ROOT/'config').glob('*.yaml')) + sorted((ROOT/'config').glob('*.json'))
    paths += [ROOT/'scripts/benchmark_gpu_pipeline.py', ROOT/'scripts/benchmark_video_pipeline.py', Path(__file__)]
    paths += sorted((ROOT/'fine tuning/results/embedding-7emotion-2026-10-15/heads').glob('*.pt'))
    for path in paths:
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def process_video(source, output, language, signature):
    print('Hashing source:', source.name, flush=True)
    source_hash = sha256(source)
    fingerprint = hashlib.sha256((source_hash+signature).encode()).hexdigest()
    folder = output/'clips'/fingerprint[:24]
    folder.mkdir(parents=True, exist_ok=True)
    item = dict(name=source.name, language=language, video=f'clips/{folder.name}/video.mp4',
                events=f'clips/{folder.name}/events.json', va=f'clips/{folder.name}/va.json', source_sha256=source_hash)
    if completed(folder, fingerprint):
        save_va_track(folder)
        print('Reusing completed GPU analysis:', source.name, flush=True)
        return item
    began = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix='vovi-video-') as temporary:
        audio = Path(temporary)/'analysis.wav'
        print('Extracting original-audio PCM for inference (no MP3 recompression)...', flush=True)
        ffmpeg('-i', source, '-map', '0:a:0', '-vn', '-ac', '1', '-ar', '16000', '-c:a', 'pcm_s16le', audio)
        with wave.open(str(audio), 'rb') as wav:
            duration = wav.getnframes()/wav.getframerate()
        if duration < 1:
            raise ValueError('At least one second of audio is required')
        print(f'Running GPU STT / CTC / speech styles / SER: {duration:.2f}s', flush=True)
        report_path = folder/'report.inprogress.json'
        try:
            subprocess.run([sys.executable, '-u', str(ROOT/'scripts/benchmark_video_pipeline.py'),
                            '--audio', str(audio), '--seconds', str(duration), '--device', 'cuda',
                            '--output', str(report_path)], cwd=ROOT, check=True)
        except subprocess.CalledProcessError as error:
            detail = ''
            if report_path.is_file():
                failed_report = json.loads(report_path.read_text(encoding='utf-8'))
                detail = failed_report.get('error', '')
            raise RuntimeError(f'GPU analysis failed: {detail or "see child-process traceback in preprocess.log"}; report: {report_path}') from error
        report = json.loads(report_path.read_text(encoding='utf-8'))
        events = finalized_events(report)
        print('Saving MP3 and browser-compatible video...', flush=True)
        mp3 = folder/'audio.tmp.mp3'
        ffmpeg('-i', audio, '-c:a', 'libmp3lame', '-b:a', '64k', mp3)
        mp3.replace(folder/'audio.mp3')
        # H.264 can be copied without a costly video re-encode. Audio is normalized to AAC.
        probe = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
            '-show_entries', 'stream=codec_name,pix_fmt', '-of', 'json', str(source)], text=True))
        stream = probe['streams'][0]
        video_args = ['-c:v', 'copy'] if stream.get('codec_name') == 'h264' and stream.get('pix_fmt') == 'yuv420p' else [
            '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '23', '-pix_fmt', 'yuv420p']
        preview = folder/'video.tmp.mp4'
        ffmpeg('-i', source, '-map', '0:v:0', '-map', '0:a:0', *video_args,
               '-c:a', 'aac', '-movflags', '+faststart', preview)
        preview.replace(folder/'video.mp4')
        save_json(folder/'events.json', dict(version=VERSION, language=language, events=events,
            scope='Precomputed LiveSession finalized events; video-clock replay; not live inference'))
        save_va_track(folder)
        report_path.replace(folder/'report.json')
        save_json(folder/'complete.json', dict(fingerprint=fingerprint, source=str(source),
            source_sha256=source_hash, pipeline_sha256=signature, duration_seconds=duration,
            language=language, event_count=len(events), processing_wall_seconds=time.perf_counter()-began,
            completed_at_utc=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat()))
    print('COMPLETE:', source.name, flush=True)
    return item


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--language', choices=['ko', 'en'], default='ko')
    parser.add_argument('--retry-failed', action='store_true', help='Retain valid completed clips and retry failed/new source files only')
    args = parser.parse_args()
    sources = sorted(p for p in args.video_dir.iterdir() if p.is_file() and p.suffix.lower() == '.mp4')
    if not sources:
        raise FileNotFoundError('No MP4 videos under '+str(args.video_dir))
    if not shutil.which('ffmpeg') or not shutil.which('ffprobe'):
        raise RuntimeError('ffmpeg and ffprobe are required')
    # Set only the extracted project copy used by this dedicated preprocessing job.
    import yaml
    config_path = ROOT/'config/stt.yaml'
    settings = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    settings['language'] = args.language
    config_path.write_text(yaml.safe_dump(settings, allow_unicode=True), encoding='utf-8')
    signature = pipeline_digest(args.language)
    args.output.mkdir(parents=True, exist_ok=True)
    install_player(args.output)
    items = []
    if args.retry_failed and (args.output/'manifest.json').is_file():
        previous = json.loads((args.output/'manifest.json').read_text(encoding='utf-8'))
        for item in previous.get('videos', []):
            folder = (args.output/item['events']).parent
            marker = folder/'complete.json'
            source = args.video_dir/item['name']
            if marker.is_file() and source.is_file():
                saved = json.loads(marker.read_text(encoding='utf-8'))
                if item.get('language') == args.language and completed(folder, saved.get('fingerprint')) and sha256(source) == item.get('source_sha256'):
                    save_va_track(folder)
                    item['va'] = f'clips/{folder.name}/va.json'
                    items.append(item)
        retained = {item['name'] for item in items}
        sources = [source for source in sources if source.name not in retained]
        print(f'Retaining {len(items)} completed clips with original provenance; retrying {len(sources)} clips.', flush=True)
    failures = []
    # Publish only complete clips; never label a partial collection as fully complete.
    save_json(args.output/'manifest.json', dict(version=VERSION, status='PROCESSING', videos=[]))
    for index, source in enumerate(sources, 1):
        print(f'[{index}/{len(sources)}] {source.name}', flush=True)
        try:
            items.append(process_video(source, args.output, args.language, signature))
        except Exception as error:
            failures.append(dict(name=source.name, error=str(error)))
            print('FAILED:', source.name, error, flush=True)
            import traceback
            traceback.print_exc()
        save_json(args.output/'manifest.json', dict(version=VERSION, status='PROCESSING', videos=items, failures=failures))
    save_json(args.output/'manifest.json', dict(version=VERSION,
        status='COMPLETE' if not failures else 'PARTIAL', videos=items, failures=failures))
    if failures:
        raise RuntimeError(f'{len(failures)} video(s) failed; completed videos are saved. Rerun to retry failed videos.')
    print('ALL COMPLETE. Playback now requires only a static file server, no GPU.', flush=True)


if __name__ == '__main__':
    main()
