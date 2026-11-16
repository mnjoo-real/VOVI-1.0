"""Verify copied files without importing ML dependencies or accessing the source project."""
import hashlib
import json
from pathlib import Path


def main():
    root=Path(__file__).resolve().parent
    manifest=json.loads((root/'bundle_manifest.json').read_text(encoding='utf8'))
    total=0
    for entry in manifest['files']:
        path=(root/entry['path']).resolve()
        if root not in path.parents:raise ValueError('Manifest path escapes bundle')
        digest=hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda:stream.read(4*1024*1024),b''):digest.update(block)
        if digest.hexdigest()!=entry['sha256']:raise ValueError('File hash mismatch: '+entry['path'])
        total+=path.stat().st_size
    print(json.dumps(dict(status='passed',files=len(manifest['files']),bytes=total),indent=2))


if __name__=='__main__':main()
