"""Build a self-contained microphone notebook without copying recordings."""
import base64
import io
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    target = ROOT/'notebooks/live_microphone_embedding_ser_gpu.ipynb'
    if target.exists():
        old = json.loads(target.read_text(encoding='utf-8'))
        if any(c.get('outputs') for c in old['cells']):
            raise ValueError('Preserve executed notebook outputs')
    base = json.loads((ROOT/'notebooks/full_audio_embedding_ser_gpu.ipynb').read_text(encoding='utf-8'))
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as bundle:
        for pattern in ('backend/*.py', 'config/*.yaml', 'config/*.json', 'requirements*.txt',
                        'frontend/*.js', 'frontend/*.html', 'frontend/*.css',
                        'frontend/assets/twemoji-14.0.2/*'):
            for path in sorted(ROOT.glob(pattern)):
                bundle.write(path, path.relative_to(ROOT).as_posix())
        for name in ('serve.py', 'serve_live.py', 'serve_colab_live.py',
                     'prepare_live_model.py', 'prepare_embedding_ser.py'):
            bundle.write(ROOT/'scripts'/name, 'scripts/'+name)
        settings = json.loads((ROOT/'config/embedding-ser.json').read_text(encoding='utf-8'))
        for key in ('head_path', 'identity_path', 'training_protocol'):
            bundle.write(ROOT/settings[key], settings[key])
    cells = []
    def add(kind, text):
        cell = dict(cell_type=kind, metadata={}, source=text.splitlines(True))
        if kind == 'code':
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    add('markdown', '''# 마이크 → Colab GPU → 자막·임시 이모지

**브라우저 Google Colab에서 T4 GPU를 선택하고 순서대로 실행하세요.**
첫 셀은 파일 추출, 두 번째는 패키지 설치, 세 번째는 모델 다운로드입니다.
네 번째 셀은 GPU 모델을 로드하고 마이크 화면을 표시합니다.
화면에서 마이크 시작을 누르고 브라우저의 마이크 사용을 허용하세요.
PC 마이크 음성은 Colab 서버로 전송됩니다. 별도의 공개 터널은 사용하지 않습니다.

frozen encoder + 학습한 7감정 head를 사용합니다. 재학습하지 않습니다.
사용자 평가는 future work로 보류 중이며 6개 이모지 매핑은 임시입니다.
이 노트북의 실제 Colab 마이크 연결·처리 지연은 아직 검증하지 않았습니다.
자막은 발화 종료와 분석 후 표시되며, 이모지는 확정 발화 단위로 갱신됩니다.
짧게 2–4초 말한 뒤 잠깐 쉬면서 먼저 확인하세요.
''')
    source = ''.join(base['cells'][1]['source'])
    lines = source.splitlines()
    payload = base64.b64encode(archive.getvalue()).decode('ascii')
    source = '\n'.join('payload = '+repr(payload) if line.startswith('payload =') else line for line in lines)
    add('code', source)
    add('code', ''.join(base['cells'][2]['source']))
    add('code', ''.join(base['cells'][3]['source']))
    add('code', '''import site, time, urllib.request
from google.colab import output

# Stop only a previous server created by this notebook.
if 'live_process' in globals() and live_process.poll() is None:
    live_process.terminate()
    live_process.wait(timeout=15)

port = 8000
proxy_origin = output.eval_js(f'google.colab.kernel.proxyPort({port})').rstrip('/')
env = os.environ.copy()
libs = [str(p) for folder in site.getsitepackages() for p in pathlib.Path(folder).glob('nvidia/*/lib')]
env['LD_LIBRARY_PATH'] = ':'.join(libs + [env.get('LD_LIBRARY_PATH', '')])
env['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

# Enable the requested emoji condition in this temporary notebook copy only.
page = root/'frontend/live.html'
html = page.read_text(encoding='utf-8')
html = html.replace('value="ahn_emoji"', 'value="ahn_emoji" selected')
html = html.replace('id="emotion-enabled" type="checkbox"', 'id="emotion-enabled" type="checkbox" checked')
page.write_text(html, encoding='utf-8')
log_path = root/'live_colab.log'
with log_path.open('w', encoding='utf-8') as log:
    live_process = subprocess.Popen([sys.executable, '-u', 'scripts/serve_colab_live.py',
        '--port', str(port), '--origin', proxy_origin], cwd=root, env=env,
        stdout=log, stderr=subprocess.STDOUT)
try:
    deadline = time.monotonic()+300
    while True:
        if live_process.poll() is not None:
            raise RuntimeError(log_path.read_text(encoding='utf-8')[-6000:])
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{port}/frontend/live.html', timeout=1) as response:
                if response.status == 200:
                    break
        except (OSError, TimeoutError):
            pass
        if time.monotonic() > deadline:
            raise TimeoutError('Model startup exceeded 5 minutes; inspect live_colab.log')
        time.sleep(1)
    print(log_path.read_text(encoding='utf-8')[-3000:])
    output.serve_kernel_port_as_iframe(port, path='/frontend/live.html', height=850)
except BaseException:
    live_process.terminate()
    raise
''')
    add('markdown', '''화면에서 **Ahn + Emotion → Emoji**와 감정 분석 체크를 확인하고 **마이크 시작**을 누르세요.
처음 추론은 준비 비용이 추가될 수 있습니다. 확률이 불확실하면 새 이모지가 나오지 않을 수 있습니다.
처리 상태의 queued_seconds가 계속 증가하면 실시간 처리 속도가 부족한 것입니다.
화면의 기록 저장은 인식 문장·감정·진단 JSON을 PC로 저장하며 마이크 음성 파일을 저장하지 않습니다.
마이크 허용이 거부되면 Chrome/Edge의 Colab 사이트 권한을 확인하세요.
별도 탭 대신 아래 노트북 내 화면을 사용하세요.
''')
    add('code', '''# 진단이 필요할 때 실행 (마이크는 화면에서 먼저 종료)
print('Server running:', live_process.poll() is None)
print(log_path.read_text(encoding='utf-8')[-5000:])
''')
    add('code', '''# 모든 사용을 마친 뒤 실행: 먼저 화면의 마이크 종료 버튼을 누르세요.
if live_process.poll() is None:
    live_process.terminate()
    live_process.wait(timeout=15)
print('Live server stopped. Colab GPU runtime도 연결 해제하면 자원 사용을 종료할 수 있습니다.')
''')
    notebook = dict(cells=cells, metadata=dict(colab=dict(name=target.name),
        accelerator='GPU', kernelspec=dict(display_name='Python 3', language='python', name='python3')),
        nbformat=4, nbformat_minor=5)
    target.write_text(json.dumps(notebook, ensure_ascii=False, indent=1)+'\n', encoding='utf-8')
    print(target)


if __name__ == '__main__':
    main()
