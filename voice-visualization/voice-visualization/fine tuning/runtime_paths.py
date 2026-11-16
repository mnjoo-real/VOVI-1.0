"""Notebook path setup: discover actual data; never translate Windows paths to Colab."""
from pathlib import Path
import os
import sys

# Optional explicit paths, evaluated inside the selected notebook runtime.
DATASET_OVERRIDE = None
OUTPUT_OVERRIDE = None
CSV_NAME = '4차년도.csv'
LOCAL_DATASET = Path('C:/Users/mnjoo/Desktop/VOVI/emotion-dataset')
LOCAL_OUTPUT = Path('C:/Users/mnjoo/Desktop/VOVI/voice-visualization/voice-visualization/fine tuning/results/va-local')


def find_dataset():
    override=DATASET_OVERRIDE or os.environ.get('VOVI_DATASET_ROOT')
    if override:
        path=Path(override).expanduser()
        if not (path/CSV_NAME).is_file():
            raise FileNotFoundError('Dataset override has no '+CSV_NAME+': '+str(path))
        return path.resolve()
    direct=[LOCAL_DATASET] if sys.platform=='win32' else [
        Path('/content/emotion-dataset'),Path('/content/drive/MyDrive/emotion-dataset'),
        Path('/content/drive/MyDrive/VOVI/emotion-dataset'),Path.cwd()/'emotion-dataset',
        Path.home()/'emotion-dataset']
    candidates={p.resolve() for p in direct if (p/CSV_NAME).is_file()}
    if not candidates and sys.platform!='win32':
        # Bounded directory walk; avoid model caches and every individual WAV.
        roots=[Path('/content'),Path('/workspace'),Path('/workspaces'),Path('/mnt/data')]
        skip={'.cache','.git','node_modules','.venv','site-packages'}
        visited=0
        for root in roots:
            if not root.is_dir(): continue
            for directory,subdirs,files in os.walk(root):
                visited+=1
                if CSV_NAME in files: candidates.add(Path(directory).resolve())
                depth=len(Path(directory).relative_to(root).parts)
                subdirs[:]=[x for x in subdirs if x not in skip] if depth<5 else []
                if visited>=2000: break
            if visited>=2000: break
    if len(candidates)>1:
        raise RuntimeError('Multiple datasets found; set DATASET_OVERRIDE explicitly: '+str(sorted(map(str,candidates))))
    if not candidates:
        raise FileNotFoundError('No dataset CSV is visible in this runtime. The confirmed Windows folder is '
            +str(LOCAL_DATASET)+'. A remote Colab kernel cannot read that Windows drive. '
            'Upload CSV and WAV folder to the runtime or Google Drive and mount it, then rerun. '
            'You can set DATASET_OVERRIDE to the actual remote folder.')
    return next(iter(candidates))


print('Runtime Python:',sys.executable,'Platform:',sys.platform,'Working directory:',Path.cwd())
print('Drive mounted:',Path('/content/drive/MyDrive').is_dir())
DATASET_ROOT=find_dataset()
audio_candidates=[p for p in DATASET_ROOT.iterdir() if p.is_dir() and any(p.glob('*.wav'))]
if not audio_candidates and not any(DATASET_ROOT.glob('*.wav')):
    raise FileNotFoundError('CSV found but no WAV folder found beneath '+str(DATASET_ROOT))
if OUTPUT_OVERRIDE:
    OUTPUT_ROOT=Path(OUTPUT_OVERRIDE).expanduser()
elif sys.platform=='win32':
    OUTPUT_ROOT=LOCAL_OUTPUT
elif Path('/content/drive/MyDrive').is_dir():
    OUTPUT_ROOT=Path('/content/drive/MyDrive/VoVi/fine tuning/va-g4')
else:
    OUTPUT_ROOT=Path('/content/vovi-fine-tuning/va-g4')
    print('Output is runtime-local: download results before Colab disconnects to retain the cache.')
OUTPUT_ROOT.mkdir(parents=True,exist_ok=True)
print('Verified DATASET_ROOT:',DATASET_ROOT)
print('OUTPUT_ROOT:',OUTPUT_ROOT)
print('Local Windows input paths are not remote Colab input paths. GPU availability is checked in the next cell.')
