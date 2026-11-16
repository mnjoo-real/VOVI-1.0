"""Explicit preparation of trained Korean audio+text emotion fusion (~2.6GB)."""
import hashlib
import json
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

ROOT = Path(__file__).resolve().parents[1]

def main():
    directory = ROOT/'data/models/korean-emotion-fusion'
    directory.mkdir(parents=True,exist_ok=True)
    api = HfApi()
    manifest = {}
    for repo, target, filename in (
        ('furence-ai/korean-ser-wav2vec2-xlsr-4class','acoustic.pt','korean_ser_wav2vec2_xlsr_4class.pt'),
        ('furence-ai/korean-ser-wav2vec2-xlsr-4class-fusion-head','fusion.pt','korean_ser_wav2vec2_xlsr_4class_fusion_head.pt')):
        info = api.model_info(repo)
        candidates = [f.rfilename for f in info.siblings if f.rfilename.endswith('.pt')]
        if filename not in candidates:
            if len(candidates) != 1:
                raise ValueError(f'Ambiguous checkpoint files in {repo}: {candidates}')
            filename = candidates[0]
        print('Preparing '+repo,flush=True)
        source = Path(hf_hub_download(repo,filename,revision=info.sha,local_dir=directory/target.replace('.pt','-download')))
        # Both paths are fixed files beneath the prepared model directory.
        if not source.resolve().is_relative_to(directory.resolve()):
            raise ValueError('Download path escaped the model directory')
        source.replace(directory/target)
        with (directory/target).open('rb') as stream:
            digest = hashlib.file_digest(stream,'sha256').hexdigest()
        manifest[target] = dict(repo=repo,revision=info.sha,file=filename,sha256=digest)
    for repo, subdir, patterns in (
        ('facebook/wav2vec2-large-xlsr-53','acoustic-config',['config.json']),
        ('klue/roberta-large','text',['config.json','model.safetensors','tokenizer*','vocab*','special_tokens_map.json'])):
        info = api.model_info(repo)
        if subdir == 'text' and not any(f.rfilename=='model.safetensors' for f in info.siblings):
            patterns.append('pytorch_model.bin')
        print('Preparing '+repo,flush=True)
        snapshot_download(repo,revision=info.sha,local_dir=directory/subdir,allow_patterns=patterns)
        manifest[subdir] = dict(repo=repo,revision=info.sha)
    (directory/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('Korean multimodal emotion models ready.',flush=True)

if __name__ == '__main__': main()
