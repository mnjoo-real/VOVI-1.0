"""Package current source and a real recording into a single runnable notebook."""
import base64
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output')
    parser.add_argument('--full-audio',action='store_true',help='Bundle the complete 17-minute recording, not the 45-second excerpt')
    args = parser.parse_args()
    target = ROOT/(args.output or ('notebooks/full_audio_embedding_ser_gpu.ipynb' if args.full_audio else 'notebooks/full_pipeline_embedding_ser_gpu.ipynb'))
    if target.exists():
        previous = json.loads(target.read_text(encoding='utf-8'))
        if any(c.get('outputs') for c in previous['cells']):
            raise ValueError('Preserve executed notebook evidence; choose a distinct --output')
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as bundle:
        for pattern in ('backend/*.py', 'config/*.yaml', 'config/*.json', 'requirements*.txt',
                        'frontend/*.js','frontend/*.html','frontend/*.css','frontend/assets/twemoji-14.0.2/*'):
            for path in sorted(ROOT.glob(pattern)):
                bundle.write(path, path.relative_to(ROOT).as_posix())
        for name in ('prepare_live_model.py', 'prepare_embedding_ser.py', 'benchmark_gpu_pipeline.py'):
            bundle.write(ROOT/'scripts'/name, 'scripts/'+name)
        ser_settings=json.loads((ROOT/'config/embedding-ser.json').read_text(encoding='utf-8'))
        for key in ('head_path','identity_path','training_protocol'):
            bundle.write(ROOT/ser_settings[key],ser_settings[key])
        source = ROOT/('data/audio/speech_full.wav' if args.full_audio else 'data/audio/speech_debug.wav')
        if args.full_audio:
            # The original file contains MP3 bytes despite its .wav name. The
            # canonical timeline is the source of the recorded duration, so
            # building the full-audio notebook needs no local audio dependency.
            timeline=json.loads((ROOT/'data/processed/speech_full_timeline.json').read_text(encoding='utf-8'))
            recording='data/audio/benchmark_recording.mp3'
            bundle.write(source,recording)
            duration=float(timeline['audio']['duration']); transform='original full recording MP3 bytes; duration from canonical timeline'
        else:
            import soundfile as sf
            from backend.audio_features import load_audio
            audio = load_audio(source)
            samples, rate = audio.waveform, 16000
            wav = io.BytesIO(); sf.write(wav, samples, rate, format='WAV', subtype='PCM_16')
            recording='data/audio/benchmark_recording.wav'
            bundle.writestr(recording, wav.getvalue())
            duration=len(samples)/rate; transform='mono 16kHz PCM16'
        bundle.writestr('data/audio/provenance.json', json.dumps(dict(source=str(source.relative_to(ROOT)),
            source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), transform=transform,
            duration_seconds=duration)))
    payload = base64.b64encode(archive.getvalue()).decode('ascii')
    cells = []
    def markdown(text):
        cells.append(dict(cell_type='markdown',metadata={},source=text.splitlines(True)))
    def code(text):
        cells.append(dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=text.splitlines(True)))
    markdown('# GPU full-backend latency: STT → Ahn 음절 시각화 + 학습한 7감정 SER → 임시 emoji\n\n'
        f'실제 **{duration:.2f}초 전체 녹음**과 학습 완료한 embedding MLP head를 포함했습니다. '
        'Colab Python GPU 커널(T4/G4)에서 모두 실행하세요. 고정 encoder는 동일 pinned revision으로 내려받습니다. '
        'encoder 가중치를 미세조정한 모델이 아니라 frozen encoder + 실제 학습한 7감정 head입니다.\n\n'
        '임시 매핑: Happiness→😄, Sadness→😢, Angry→😡, Neutral→😐, Fear→😰, Surprise→😮. '
        'Disgust는 표시 보류합니다. 😌·😍를 확률 세기로 나눠 만들지 않습니다. '
        '기존 8개 구조는 보존하고 이번 실행은 6개만 사용합니다. 사용자 적합도 평가는 future work로 보류했습니다.\n\n'
        'confidence 0.65 / margin 0.15는 미보정 공학 값입니다. 녹음 PCM의 가상 도착으로 STT부터 새로 실행합니다. '
        '결과에는 cold start, warmup, RTF, partial 응답 지연, endpoint 이후 final 지연, 마지막 단어 이후 final 지연, 큐 적체, 단계별 시간을 저장합니다. '
        '마이크·네트워크·브라우저·ESP32/OLED 전체 지연 또는 정확도는 검증하지 않습니다.\n')
    code('import base64, io, pathlib, tempfile, zipfile, subprocess, sys, os, json\n'
         'import shutil\n'
         'print("Python:", sys.executable, "Platform:", sys.platform)\n'
         'if shutil.which("nvidia-smi") is None:\n'
         '    raise RuntimeError("GPU diagnostic nvidia-smi is unavailable in this kernel. Select the Colab Python GPU/T4 runtime and reconnect; this may be a CPU runtime or a different server.")\n'
         'print(subprocess.check_output(["nvidia-smi"], text=True))\n'
         'root = pathlib.Path(tempfile.mkdtemp(prefix="ahn-t4-"))\n'
         f'payload = "{payload}"\n'
         'with zipfile.ZipFile(io.BytesIO(base64.b64decode(payload))) as bundle:\n'
         '    for item in bundle.infolist():\n'
         '        if not (root/item.filename).resolve().is_relative_to(root.resolve()):\n'
         '            raise ValueError("Unsafe archive path")\n'
         '    bundle.extractall(root)\n'
         'print("Project:", root)\n')
    code('def run(*args, env=None):\n'
         '    subprocess.run([sys.executable, *args], cwd=root, env=env, check=True)\n'
         'run("-m", "pip", "install", "-r", "requirements.txt", "-r", "requirements-alignment.txt", "nvidia-cublas-cu12", "nvidia-cudnn-cu12>=9,<10")\n')
    code('run("scripts/prepare_live_model.py")\n'
         'run("scripts/prepare_embedding_ser.py")\n'
         'import yaml\nfrom huggingface_hub import snapshot_download\n'
         'cfg = yaml.safe_load((root/"config/alignment.yaml").read_text())\n'
         'snapshot_download(cfg["model"], revision=cfg["revision"], allow_patterns=["config.json","pytorch_model.bin","model.safetensors","preprocessor_config.json","tokenizer*","vocab.json","special_tokens_map*"])\n')
    code('import site\n'
         'from google.colab import drive\n'
         'drive_root = pathlib.Path("/content/drive/MyDrive")\n'
         'if not drive_root.is_dir(): drive.mount("/content/drive")\n'
         f'output_root = drive_root/"0_VOVI/fine tuning/provisional-full-pipeline-2026-10-15/{"full-audio" if args.full_audio else "excerpt-45s"}"\n'
         'output_root.mkdir(parents=True, exist_ok=True)\n'
         'report_path = output_root/"gpu_pipeline_report.json"\n'
         'if report_path.exists():\n'
         '    raise FileExistsError("A saved pipeline report already exists; choose a new output_root to preserve it")\n'
         'env = os.environ.copy()\n'
         'libs = [str(p) for folder in site.getsitepackages() for p in pathlib.Path(folder).glob("nvidia/*/lib")]\n'
         'env["LD_LIBRARY_PATH"] = ":".join(libs + [env.get("LD_LIBRARY_PATH", "")])\n'
         'env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"\n'
         'try:\n'
         f'    run("scripts/benchmark_gpu_pipeline.py", "--device", "cuda", "--output", str(report_path), "--audio", "{recording}", "--seconds", "{duration}", env=env)\n'
         'finally:\n'
         '    if report_path.exists():\n'
         '        report = json.loads(report_path.read_text())\n'
         '        from IPython.display import JSON, display\n'
         '        display(JSON({k:v for k,v in report.items() if k != "results"}, expanded=True))\n'
         '        print("REPORT_JSON_BEGIN")\n'
         '        print(json.dumps({k:v for k,v in report.items() if k != "results"}, ensure_ascii=False))\n'
         '        print("REPORT_JSON_END")\n')
    code('from IPython.display import HTML, display\nfrom html import escape\n'
         'if report["status"] != "PASS":\n'
         '    raise RuntimeError("Inference failed; no emoji results to display")\n'
         'rows = []\n'
         'for event in report["final_caption_emotions"]:\n'
         '    selected = event.get("emotion", {}).get("emoji_selection", {})\n'
         '    image = ""\n'
         '    if selected.get("status") == "selected":\n'
         '        asset = (root/"frontend"/selected["asset"]).read_bytes()\n'
         '        encoded = base64.b64encode(asset).decode("ascii")\n'
         '        image = " <img width=28 height=28 alt=\\\"" + escape(selected["role"], quote=True) + "\\\" src=\\\"data:image/svg+xml;base64," + encoded + "\\\">"\n'
         '    rows.append("<p>" + escape(event["text"]) + image + "</p>")\n'
         'display(HTML("<div style=\\\"background:#303030;color:white;padding:20px\\\">" + "".join(rows) + "</div>"))\n')
    markdown('## 결과 해석\n\n`final_response_after_last_word_seconds`는 마지막 인식 단어가 끝난 뒤 final 자막 backend 응답이 준비될 때까지의 시간입니다. endpoint silence, 직렬 처리 대기, ASR·정렬·음향·SER 비용을 포함합니다. `final_response_after_endpoint_seconds`는 endpoint가 감지된 뒤의 backend 비용만 보며, `partial_response_latency_seconds`는 수정 가능한 partial 응답 비용입니다.\n\n실행 후 **Ctrl+S**로 이 노트북을 저장하고 “실행 후 저장했어”라고 알려주세요. 저장된 출력의 GPU 이름, 단계별 시간, RTF, 대기 누적 및 오류를 확인하겠습니다. `PASS`는 모델 실행 성공이며 실제 마이크부터 안경 디스플레이까지의 실시간 시스템 검증 완료를 뜻하지 않습니다.\n')
    for index, cell in enumerate(cells):
        cell['id'] = f't4-cell-{index}'
    target.write_text(json.dumps(dict(cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3')),nbformat=4,nbformat_minor=5),ensure_ascii=False,indent=1),encoding='utf-8')
    print(f'Created {target.name}: {target.stat().st_size:,} bytes')


if __name__ == '__main__':
    import sys
    sys.path.insert(0,str(ROOT))
    main()
