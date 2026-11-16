"""Explicitly download only the pinned frozen encoder; trained head is bundled."""
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    from huggingface_hub import snapshot_download
    from backend.embedding_ser import file_hash
    settings=json.loads((ROOT/'config/embedding-ser.json').read_text(encoding='utf-8'))
    identity=json.loads((ROOT/settings['identity_path']).read_text(encoding='utf-8'))
    snapshot_download(identity['model_id'],revision=identity['revision'],local_dir=ROOT/settings['encoder_dir'],
                      allow_patterns=['config.json','model.safetensors','preprocessor_config.json'])
    for name,expected in identity['model_files_sha256'].items():
        if file_hash(ROOT/settings['encoder_dir']/name)!=expected: raise ValueError('Encoder checksum mismatch')
    if not (ROOT/settings['head_path']).is_file(): raise FileNotFoundError('Trained head is missing; do not substitute a random head')
    print('Pinned encoder and bundled trained SER head are ready.',flush=True)


if __name__=='__main__': main()
