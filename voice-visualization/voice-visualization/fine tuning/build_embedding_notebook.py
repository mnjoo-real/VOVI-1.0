"""Create a standalone Colab notebook with fixed split/labels and implementation."""
import base64
import hashlib
import io
import json
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parent


def main():
    baseline=ROOT/'results/soft-label-va-2026-10-15'
    scripts=['annotations.py','extract_va.py','train_va_soft_labels.py','extract_frozen_embeddings.py',
             'train_embedding_soft_labels.py','embedding_colab_setup.py','test_embedding_workflow.py']
    buffer=io.BytesIO()
    with zipfile.ZipFile(buffer,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as archive:
        for name in scripts: archive.write(ROOT/name,name)
        for name in ['split_manifest.jsonl','protocol.json','summary.json','test_predictions.csv']:
            archive.write(baseline/name,'baseline/'+name)
        pilot=json.loads((ROOT/'results/embedding-pilot-2026-10-15/identity.json').read_text(encoding='utf-8'))
        archive.writestr('reference_model_files.json',json.dumps(pilot['model_files_sha256']))
    packed=buffer.getvalue(); payload=base64.b64encode(packed).decode('ascii')
    cells=[]
    def md(text): cells.append(dict(cell_type='markdown',metadata={},source=text.splitlines(True)))
    def code(text): cells.append(dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=text.splitlines(True)))
    md('# 1B: Frozen audio embedding → 7감정 soft-label 학습 (Colab G4)\n\n'
       'G4 GPU 런타임에서 위에서 아래로 **모두 실행**하세요. Drive에 이미 있는 '
       '`MyDrive/0_VOVI/emotion-dataset/{4차년도,5차년도,5차년도_2차}.zip`을 사용합니다. '
       '코드·평가자 응답·기존 고정 분할·VA 기준 결과가 이 노트북에 포함되어 있어 추가 업로드는 필요 없습니다. '
       '원본 오디오와 모델 가중치는 포함하지 않습니다. 첫 실행은 pinned 모델을 내려받습니다.\n\n'
       '마지막 encoder hidden state의 전체 발화 시간 평균(1,024차원)을 추출하고 '
       '**embedding-only / embedding+VA**를 비교합니다. encoder는 고정하고 작은 head만 학습합니다. '
       '정답은 기존 5명의 감정 응답 비율이고, emoji 정답이나 VA 회귀 정답을 만들지 않습니다.\n\n'
       '기존 split: train 30,805 / dev 6,585 / test 6,585. 화자 ID가 없고 이미 전체 분포와 VA test를 '
       '탐색했으므로 탐색적 내부 비교입니다. 모델 라이선스: CC BY-NC-SA 4.0.\n')
    code('from pathlib import Path\nimport os, sys, json, subprocess, tempfile, base64, io, zipfile, hashlib\n'
         'os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"\n'
         'DRIVE_ROOT = Path("/content/drive/MyDrive")\n'
         'if not DRIVE_ROOT.is_dir():\n'
         '    from google.colab import drive\n    drive.mount("/content/drive")\n'
         'DRIVE_DATA = DRIVE_ROOT / "0_VOVI/emotion-dataset"\n'
         'AUDIO_ROOT = Path("/content/vovi-embedding-audio")\n'
         'OUTPUT_ROOT = DRIVE_ROOT / "0_VOVI/fine tuning/embedding-7emotion-2026-10-15"\n'
         'OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)\n'
         'CACHE = OUTPUT_ROOT / "cache"\nHEADS = OUTPUT_ROOT / "heads"\n'
         'print("Inputs:", DRIVE_DATA, "\\nOutputs:", OUTPUT_ROOT)\n')
    md('## 코드와 고정 분할 복원\n\n설치는 runtime 패키지에만 적용됩니다. 기존 Drive VA 결과를 덮어쓰지 않습니다.\n')
    code(f'PAYLOAD = "{payload}"\n'
         'packed = base64.b64decode(PAYLOAD)\n'
         f'assert hashlib.sha256(packed).hexdigest() == "{hashlib.sha256(packed).hexdigest()}"\n'
         'WORK = Path(tempfile.mkdtemp(prefix="vovi-embedding-"))\n'
         'with zipfile.ZipFile(io.BytesIO(packed)) as bundle:\n'
         '    for item in bundle.infolist():\n'
         '        if not (WORK/item.filename).resolve().is_relative_to(WORK.resolve()):\n'
         '            raise ValueError("Unsafe package member")\n'
         '    bundle.extractall(WORK)\n'
         'def run(*args):\n    subprocess.run([sys.executable, *args], cwd=WORK, check=True)\n'
         'run("-m", "pip", "install", "transformers==4.57.6", "huggingface_hub>=0.30,<1", '
         '"numpy>=2,<3", "scipy>=1.13", "soundfile>=0.12", "safetensors>=0.4", "scikit-learn>=1.5,<2")\n'
         'import torch\n'
         'if not torch.cuda.is_available(): raise RuntimeError("Select Colab GPU runtime; CPU fallback is disabled")\n'
         'print("GPU:", torch.cuda.get_device_name(0), "Torch:", torch.__version__)\n'
         'run("test_embedding_workflow.py", "-v")\n'
         'BASELINE = WORK / "baseline"\n'
         'for name in ["split_manifest.jsonl", "protocol.json", "summary.json"]:\n'
         '    source = BASELINE/name\n    target = OUTPUT_ROOT/("baseline_"+name)\n'
         '    if target.exists() and target.read_bytes() != source.read_bytes():\n'
         '        raise ValueError("Stored baseline identity differs; choose a new OUTPUT_ROOT")\n'
         '    if not target.exists(): target.write_bytes(source.read_bytes())\n')
    md('## 학습 규약 고정\n\n결과를 보기 전에 고정합니다. 각 입력 방식에서 선형 softmax와 hidden=64 Tanh MLP '
       '두 개만 비교하고 dev soft CE로 하나를 선택합니다. Adam learning rate는 선형 0.003 / MLP 0.0015, '
       'weight decay=0.0001, 최대 150 epoch, patience=20, full batch, seed=20261015입니다. '
       '표준화는 train만 사용합니다. feature mode별 dev 승자만 test에서 평가하고 test로 재조정하지 않습니다.\n')
    code('plan = {"split_sha256": hashlib.sha256((BASELINE/"split_manifest.jsonl").read_bytes()).hexdigest(),\n'
         '        "features": ["embedding_1024", "embedding_1024_plus_VA_2"],\n'
         '        "heads": ["linear", "mlp64_tanh"], "seed": 20261015,\n'
         '        "epochs": 150, "patience": 20, "learning_rates": [0.003, 0.0015],\n'
         '        "weight_decay": 0.0001, "selection": "dev soft CE per feature mode",\n'
         '        "encoder_frozen": True, "speaker_independent": False}\n'
         'plan_path = OUTPUT_ROOT/"predeclared_plan.json"\n'
         'if plan_path.exists() and json.loads(plan_path.read_text()) != plan:\n'
         '    raise ValueError("Plan changed: choose a separate experiment folder")\n'
         'if not plan_path.exists(): plan_path.write_text(json.dumps(plan, indent=2))\n'
         'print(json.dumps(plan, indent=2))\n')
    md('## 오디오 준비와 pinned 모델\n\nZIP은 읽기 전용으로 두고 WAV만 Colab 로컬 디스크에 풀어 사용합니다. '
       '재실행 시 완료된 로컬 추출은 재사용하며, 중단된 ZIP 추출은 CRC를 확인하며 이어갑니다. '
       '발화를 자르거나 chunk로 대체하지 않습니다.\n')
    code('sys.path.insert(0, str(WORK))\n'
         'from embedding_colab_setup import prepare_audio\n'
         'prepare_audio(DRIVE_DATA, AUDIO_ROOT)\n'
         'from huggingface_hub import snapshot_download\n'
         'MODEL = Path(snapshot_download("audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim",\n'
         '    revision="6eba34a2485ea31cb03600241787c3a5edab8626",\n'
         '    allow_patterns=["config.json", "model.safetensors", "preprocessor_config.json"]))\n'
         'from extract_frozen_embeddings import digest\n'
         'expected = json.loads((WORK/"reference_model_files.json").read_text())\n'
         'for name, sha in expected.items():\n'
         '    if digest(MODEL/name) != sha: raise ValueError("Pinned model bytes differ: "+name)\n'
         'print("Verified pinned model:", MODEL)\n')
    md('## 실제 음성 pilot → 전체 추출\n\nPilot는 원래 train 음성 15개로만 수행합니다. 기존 VA 재현 오차도 검사합니다. '
       '이후 전체 43,975개를 추출합니다. SQLite에 음성별로 commit하므로 runtime 중단 후 '
       '같은 OUTPUT_ROOT로 모두 실행하면 완료된 embedding을 재사용합니다. '
       '차원·모델·고정 분할·오디오 SHA가 다르면 중단합니다. 전체 벡터 payload는 약 180MB이며 SQLite·로그 공간은 별도입니다.\n')
    code('extract_args = ["extract_frozen_embeddings.py", "--split-manifest", str(BASELINE/"split_manifest.jsonl"),\n'
         '    "--dataset-root", str(AUDIO_ROOT), "--model-dir", str(MODEL),\n'
         '    "--output", str(CACHE), "--device", "cuda", "--threads", "4"]\n'
         'run(*extract_args, "--pilot")\n'
         'print((CACHE/"pilot_summary.json").read_text())\n'
         'run(*extract_args)\n'
         'extraction = json.loads((CACHE/"extraction_summary.json").read_text())\n'
         'if not extraction["complete"] or extraction["cached_records"] != 43975:\n'
         '    raise RuntimeError("Incomplete cache: training is not allowed")\n'
         'print(json.dumps(extraction, ensure_ascii=False, indent=2))\n')
    md('## Head 학습과 기존 VA-only 비교\n\n완료된 head 실험은 재학습·test 재평가하지 않고 저장 결과만 표시합니다. '
       '학습 중 중단됐다면 같은 규약으로 재학습하지만 embedding 추출은 다시 하지 않습니다.\n')
    code('if not (HEADS/"summary.json").exists():\n'
         '    run("train_embedding_soft_labels.py", "--baseline", str(BASELINE),\n'
         '        "--cache", str(CACHE/"embeddings.sqlite"), "--output", str(HEADS), "--device", "cuda")\n'
         'from IPython.display import Markdown, display\n'
         'display(Markdown((HEADS/"README.md").read_text()))\n'
         'print("EMBEDDING_COMPARISON_SUMMARY_BEGIN")\n'
         'print((HEADS/"summary.json").read_text())\n'
         'print("EMBEDDING_COMPARISON_SUMMARY_END")\n'
         'print("All outputs saved to:", OUTPUT_ROOT)\n')
    md('## 실행 후 확인\n\n`heads/README.md`의 비교 표, `heads/summary.json`, 연차·합의도별 '
       '`test_stratified_metrics.csv`, 감정별 `*_majority_confusion.csv`를 함께 확인합니다. '
       'VA-only보다 좋아져도 화자 독립·DHH 이모지 적합도·한국어 VA 정확도가 검증됐다는 뜻은 아닙니다. '
       '기존 live 모델과 표시 threshold는 바꾸지 않습니다. 실행 후 노트북을 저장해 출력도 보존하세요.\n')
    for i,cell in enumerate(cells): cell['id']=f'embedding-{i}'
    target=ROOT/'embedding_soft_labels_g4.ipynb'
    if target.exists() and any(c.get('outputs') for c in json.loads(target.read_text(encoding='utf-8'))['cells']):
        raise ValueError('Saved execution outputs exist; preserve the notebook')
    notebook=dict(cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),
        accelerator='GPU',colab=dict(name=target.name,provenance=[])),nbformat=4,nbformat_minor=5)
    target.write_text(json.dumps(notebook,ensure_ascii=False,indent=1),encoding='utf-8')
    print(f'Built {target.name}; package={len(packed):,} bytes, notebook={target.stat().st_size:,} bytes; no audio or weights embedded.')


if __name__=='__main__': main()
