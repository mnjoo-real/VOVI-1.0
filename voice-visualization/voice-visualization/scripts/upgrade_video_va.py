"""Export saved raw VA and refresh the replay UI without inference or GPU."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.preprocess_video_replay import install_player, save_json, save_va_track


def upgrade(folder):
    folder = Path(folder)
    manifest_path = folder/'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    for item in manifest.get('videos', []):
        clip = (folder/item['events']).parent
        save_va_track(clip)
        item['va'] = f'clips/{clip.name}/va.json'
        track = json.loads((clip/'va.json').read_text(encoding='utf-8'))
        valid = sum(row['status'] == 'ok' for row in track['observations'])
        print(f"VA exported: {item['name']} | {valid}/{len(track['observations'])} utterances", flush=True)
    install_player(folder)
    save_json(manifest_path, manifest)
    print('VA replay ready. No STT/SER rerun or GPU inference was performed.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    upgrade(parser.parse_args().directory)
