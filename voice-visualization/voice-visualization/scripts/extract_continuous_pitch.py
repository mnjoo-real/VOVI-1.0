"""Cache a full source-clock pYIN track, without modifying production timelines."""
import argparse
from dataclasses import replace
import hashlib
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.audio_features import AudioFeatureConfig, load_audio
from backend.continuous_pitch import extract_continuous_pitch

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, default=ROOT/"data/audio/speech_full.wav")
    parser.add_argument("--output", type=Path, default=ROOT/"data/processed/speech_full_f0_track.npz")
    args = parser.parse_args()
    config = replace(AudioFeatureConfig.load(ROOT/"config/audio_features.yaml"), mode="continuous")
    if args.audio.resolve() == args.output.resolve():
        raise ValueError("Cache must not overwrite source audio")
    print("Loading full audio once; continuous pYIN tracking starts (no word resets)", flush=True)
    with args.audio.open("rb") as source:
        source_hash = hashlib.file_digest(source,"sha256").hexdigest()
    audio = load_audio(args.audio, config.sample_rate)
    track = extract_continuous_pitch(audio.waveform, audio.sample_rate, config)
    with args.audio.open("rb") as source:
        track.metadata["source_audio_sha256"] = hashlib.file_digest(source,"sha256").hexdigest()
    if source_hash != track.metadata["source_audio_sha256"]:
        raise RuntimeError("Source audio changed during tracking; cache not saved")
    track.metadata.update(source_audio=args.audio.name, source_sample_rate=audio.source_sample_rate, source_channels=audio.source_channels)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    track.save(args.output)
    print(f"Saved {len(track.timestamps)} frames; {int(track.voiced.sum())} reliable voiced", flush=True)

if __name__ == "__main__": main()
