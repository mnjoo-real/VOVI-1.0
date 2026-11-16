"""Package standalone analysis/inference scripts, without dataset uploads."""
import base64
import io
import json
from pathlib import Path
import zipfile

ROOT=Path(__file__).parent


def main():
    archive=io.BytesIO()
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for name in ('annotations.py','extract_va.py'):
            z.write(ROOT/name,name)
    payload=base64.b64encode(archive.getvalue()).decode('ascii')
    cells=[]
    def md(s): cells.append(dict(cell_type='markdown',metadata={},source=s.splitlines(True)))
    def code(s): cells.append(dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=s.splitlines(True)))
    md('# G4: audEERING VA extraction and five-annotator preservation\n\n현재 연구 단계는 **추론·응답 조합 분석**입니다. 가중치 fine-tuning이나 threshold 학습은 실행하지 않습니다. 기존 live 모델은 Korean 4-class fusion이며, 이 노트북은 별도의 audEERING VA 모델입니다.\n\n먼저 Google Drive에 `emotion-dataset` 폴더(CSV와 WAV 포함, 약 8.14GB)를 올리고 Colab 런타임에 Drive를 연결하세요. VS Code Colab 확장에서는 `Colab: Mount Google Drive to Server...` 명령을 사용할 수 있습니다. 아래 경로를 실제 경로에 맞춘 뒤 G4 Python 커널에서 모두 실행합니다. 소스 코드 업로드는 필요 없습니다.\n\n음성 하나당 VA를 한 번 추출하여 5개 라벨에 연결합니다. 응답 비율은 합의도이며 감정 세기·VA 정답이 아닙니다. 모델은 연구·비상업용 CC BY-NC-SA 4.0입니다.\n')
    code((ROOT/'runtime_paths.py').read_text(encoding='utf-8'))
    code('import base64,io,zipfile,tempfile,subprocess,sys,json\n'
         'work=Path(tempfile.mkdtemp(prefix="vovi-va-"))\n'
         f'payload="{payload}"\n'
         'with zipfile.ZipFile(io.BytesIO(base64.b64decode(payload))) as bundle:\n'
         '    for item in bundle.infolist():\n'
         '        if not (work/item.filename).resolve().is_relative_to(work.resolve()): raise ValueError("Unsafe package path")\n'
         '    bundle.extractall(work)\n'
         'def run(*args):\n'
         '    subprocess.run([sys.executable,*args],cwd=work,check=True)\n'
         'run("-m","pip","install","transformers>=4.50,<5","huggingface_hub>=0.30,<1","numpy>=2,<3","scipy","soundfile","safetensors")\n'
         'import torch\n'
         'if not torch.cuda.is_available(): raise RuntimeError("CUDA GPU required")\n'
         'gpu=torch.cuda.get_device_name(0)\n'
         'print("GPU:",gpu)\n'
         'if not ("RTX PRO 6000" in gpu and "Blackwell" in gpu): raise RuntimeError("Select the previously verified Colab G4 GPU runtime")\n')
    code('run("annotations.py","--dataset",str(DATASET_ROOT),"--output",str(OUTPUT_ROOT))\n'
         'from IPython.display import JSON,display\n'
         'composition=json.loads((OUTPUT_ROOT/"annotation_composition.json").read_text())\n'
         'display(JSON({scope:{k:composition[scope][k] for k in ("rows","groups","multiple_nonneutral_total")} for scope in ("all_csv_rows","audio_matched_rows")},expanded=True))\n')
    md('## 전체 VA 추출\n\n최초 실행은 모델 다운로드와 14,590개 음성 추론에 시간이 걸립니다. 실제 소요시간은 G4에서 측정해야 합니다. 중단해도 같은 OUTPUT_ROOT에서 다시 실행하면 동일 CSV·모델 revision·음성 SHA에 대해 완료 결과를 재사용합니다. 실패한 음성은 재시도하고 없는 16개 음성은 missing_audio로 기록합니다. 긴 음성도 자르지 않습니다.\n')
    code('run("extract_va.py","--dataset",str(DATASET_ROOT),"--output",str(OUTPUT_ROOT),"--require-g4")\n'
         'summary=json.loads((OUTPUT_ROOT/"extraction_summary.json").read_text())\n'
         'manifest=json.loads((OUTPUT_ROOT/"extraction_manifest.json").read_text())\n'
         'display(JSON(summary,expanded=True))\n'
         'print("VA_EXTRACTION_SUMMARY_BEGIN")\n'
         'print(json.dumps({"summary":summary,"manifest":manifest}))\n'
         'print("VA_EXTRACTION_SUMMARY_END")\n'
         'print("Saved:",OUTPUT_ROOT)\n')
    md('## 保存 / 저장\n\n실행 후 Ctrl+S로 노트북 출력을 저장하세요. `va_records.jsonl`은 발화별 VA와 모든 평가자 정보를, `va_by_annotator.csv`는 5개 평가 슬롯별 연결 결과를 보존합니다. 같은 음성의 5개 행은 독립 표본이 아닙니다. SQLite 캐시·모델 revision·오류·누락 상태도 Drive에 남습니다. 결과를 확인한 후 threshold 분석과 emoji 재설계를 진행합니다.\n')
    for i,c in enumerate(cells): c['id']=f'va-cell-{i}'
    target=ROOT/'va_extraction_g4.ipynb'
    if target.exists() and any(c.get('outputs') for c in json.loads(target.read_text(encoding='utf-8'))['cells']):
        raise ValueError('Preserve saved execution evidence; choose a new notebook name')
    target.write_text(json.dumps(dict(cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3')),nbformat=4,nbformat_minor=5),ensure_ascii=False,indent=1),encoding='utf-8')
    print('Built '+target.name+'; dataset is not embedded')


if __name__=='__main__': main()
