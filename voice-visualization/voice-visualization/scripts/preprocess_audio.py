"""Command-line entry point; run from any working directory."""
import argparse
from dataclasses import replace
import logging
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.asr import STTConfig
from backend.preprocess import preprocess_audio


def main():
    parser = argparse.ArgumentParser(description="Transcribe local audio once into a shared analyzed caption timeline")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "config/stt.yaml")
    parser.add_argument("--model")
    parser.add_argument("--language", help="Language code, or 'auto' for detection")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"))
    parser.add_argument("--compute-type")
    parser.add_argument("--audio-feature-config", type=Path, default=ROOT / "config/audio_features.yaml")
    parser.add_argument("--skip-audio-features", action="store_true", help="Generate a Milestone 2 timing-only timeline")
    parser.add_argument("--speech-style-config", type=Path, help="Use a speech-style config with its explicitly named full source")
    parser.add_argument("--skip-speech-style", action="store_true", help="Keep Milestone 3 measurement-only output")
    parser.add_argument("--skip-visual-mapping", action="store_true", help="Keep Milestone 4 semantic-only output")
    parser.add_argument("--mapping-config", type=Path, default=ROOT / "config/ahn.yaml")
    parser.add_argument('--alignment-config', type=Path, default=ROOT / 'config/alignment.yaml')
    parser.add_argument('--skip-syllable-alignment', action='store_true', help='Recovery/timing-only mode; do not load alignment model')
    parser.add_argument('--allow-alignment-model-download', action='store_true', help='Explicitly permit first-use Korean alignment model download')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        config = STTConfig.load(args.config)
        overrides = {name: value for name, value in {
            "model": args.model, "language": args.language,
            "device": args.device, "compute_type": args.compute_type,
        }.items() if value is not None}
        if overrides.get("language") == "auto":
            overrides["language"] = None
        feature_config = None
        if not args.skip_audio_features:
            from backend.audio_features import AudioFeatureConfig
            feature_config = AudioFeatureConfig.load(args.audio_feature_config)
        style_config = None
        if args.speech_style_config:
            from backend.speech_style import SpeechStyleConfig
            style_config = SpeechStyleConfig.load(args.speech_style_config)
        mapping_config = None
        if not args.skip_visual_mapping:
            from backend.ahn_mapping import MappingConfig
            mapping_config = MappingConfig.load(args.mapping_config)
        from backend.syllable_alignment import AlignmentConfig
        alignment_config = None if args.skip_syllable_alignment else AlignmentConfig.load(args.alignment_config)
        preprocess_audio(args.input, args.output, replace(config, **overrides),
                         feature_config=feature_config, skip_audio_features=args.skip_audio_features,
                         speech_style_config=style_config, skip_speech_style=args.skip_speech_style,
                         skip_visual_mapping=args.skip_visual_mapping, mapping_config=mapping_config,
                         alignment_config=alignment_config, skip_syllable_alignment=args.skip_syllable_alignment,
                         allow_alignment_model_download=args.allow_alignment_model_download)
    except Exception as error:
        logging.error("Preprocessing failed: %s. Check the input file, STT config, installed dependencies, model download access, and device/compute-type compatibility.", error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
