"""Copy D0 runtime assets with original relative layout into a new empty folder."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parents[1]


def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination',type=Path,required=True)
    args=parser.parse_args();destination=args.destination.resolve()
    if destination.exists() and any(destination.iterdir()):raise FileExistsError('Destination must be empty')
    destination.mkdir(parents=True,exist_ok=True)
    paths=['backend/__init__.py','backend/embedding_ser.py','backend/emoji_structure.py',
        'config/embedding-ser.json','config/emotion.yaml','config/emoji-structure.json','config/ser-emoji-mapping.json',
        'fine tuning/results/cpu-pilot/model/config.json',
        'fine tuning/results/cpu-pilot/model/preprocessor_config.json',
        'fine tuning/results/cpu-pilot/model/model.safetensors',
        'fine tuning/results/cpu-pilot/model_snapshot.json',
        'fine tuning/results/embedding-7emotion-2026-10-15/cache/identity.json',
        'fine tuning/results/embedding-7emotion-2026-10-15/heads/embedding_mlp64.pt',
        'fine tuning/results/embedding-7emotion-2026-10-15/heads/protocol.json',
        'fine tuning/results/embedding-7emotion-2026-10-15/heads/selection_before_test.json',
        'fine tuning/results/embedding-7emotion-2026-10-15/heads/summary.json',
        'fine tuning/results/ser-calibration-abstention-2026-10-21/parameters_before_test.json']
    assets=set()
    for config in ['emoji-structure.json','ser-emoji-mapping.json']:
        items=json.loads((ROOT/'config'/config).read_text(encoding='utf8'))['items']
        for item in items.values() if isinstance(items,dict) else items:
            assets.add(item['asset_url'].rsplit('/',1)[-1])
    paths+=['frontend/assets/twemoji-14.0.2/'+name for name in sorted(assets)]
    paths+=['frontend/assets/twemoji-14.0.2/LICENSE-GRAPHICS']
    copied=[]
    for relative in paths:
        source=ROOT/relative;target=destination/relative
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
        original_sha=sha(source);transform=None
        if relative=='backend/embedding_ser.py':
            text=target.read_text(encoding='utf8')
            old='from backend.emoji_structure import attach_presentation, SER_POLICY'
            assert text.count(old)==1
            target.write_text(text.replace(old,'from .emoji_structure import attach_presentation, SER_POLICY'),encoding='utf8')
            transform='Use package-relative emoji_structure import; inference logic unchanged.'
        final_sha=sha(target)
        if transform is None and original_sha!=final_sha:raise ValueError('Copy hash mismatch: '+relative)
        copied.append(dict(path=relative,source=relative,source_sha256=original_sha,sha256=final_sha,transform=transform))
        print('Copied '+relative,flush=True)
    for source in sorted((ROOT/'scripts/d0_bundle_template').iterdir()):
        if not source.is_file() or source.suffix=='.pyc':continue
        target=destination/source.name;shutil.copy2(source,target)
        copied.append(dict(path=source.name,source=str(source.relative_to(ROOT)),source_sha256=sha(source),sha256=sha(target),transform=None))
    manifest=dict(model='D0 + Embedding',labels=['happiness','angry','disgust','fear','neutral','sadness','surprise'],
        encoder_revision='6eba34a2485ea31cb03600241787c3a5edab8626',files=copied,
        runtime_paths='Relative to bundle root; original folder layout preserved.',
        default='Uncalibrated raw probabilities and original fixed thresholds; calibration/dev policy opt-in.')
    (destination/'bundle_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps(dict(destination=str(destination),files=len(copied),bytes=sum((destination/r['path']).stat().st_size for r in copied)),ensure_ascii=True))


if __name__=='__main__':main()
