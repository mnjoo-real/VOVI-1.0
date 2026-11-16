"""Explicit download of the confirmed pinned Twemoji survey stimuli and license."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]


def main():
    structure = json.loads((ROOT/'config/emoji-structure.json').read_text(encoding='utf-8'))
    target = ROOT/'frontend/assets/twemoji-14.0.2'
    target.mkdir(parents=True,exist_ok=True)
    manifest = {}
    for item in structure['items']:
        with urlopen(item['asset_url'],timeout=60) as response:
            data = response.read()
        if b'<svg' not in data or b'<script' in data.lower():
            raise ValueError('Invalid SVG asset')
        filename = item['asset_url'].rsplit('/',1)[-1]
        (target/filename).write_bytes(data)
        manifest[filename] = dict(source=item['asset_url'],sha256=hashlib.sha256(data).hexdigest())
    license_url = 'https://raw.githubusercontent.com/twitter/twemoji/v14.0.2/LICENSE-GRAPHICS'
    with urlopen(license_url,timeout=60) as response:
        (target/'LICENSE-GRAPHICS').write_bytes(response.read())
    (target/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    (target/'ATTRIBUTION.md').write_text('Twemoji 14.0.2 graphics by Twitter and contributors.\n'
        'Licensed under CC BY 4.0; unmodified assets.\n'
        'https://github.com/twitter/twemoji/tree/v14.0.2\n'
        'https://creativecommons.org/licenses/by/4.0/\n',encoding='utf-8')
    print(f"Prepared {len(structure['items'])} unmodified survey-version Twemoji SVGs and attribution")


if __name__ == '__main__': main()
