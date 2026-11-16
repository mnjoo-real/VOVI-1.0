"""Explicitly download a smaller multilingual live ASR model into the workspace."""
import argparse
from pathlib import Path
from faster_whisper.utils import download_model

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=('base', 'tiny'), default='base')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    target = root/'data/models'/('faster-whisper-'+args.model)
    download_model(args.model, output_dir=str(target))
    print(f'Model ready: data/models/faster-whisper-{args.model}', flush=True)

if __name__ == '__main__': main()
