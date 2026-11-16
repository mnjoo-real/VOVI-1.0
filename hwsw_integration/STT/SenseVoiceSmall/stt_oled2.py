"""Laptop microphone -> SenseVoice-Small (sherpa-onnx, int8) -> transcript on OLED2.

SenseVoice is not a streaming model: text appears as a refreshed partial about every
second while you speak, then as the final text after a short silence.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import oled_common  # noqa: E402
from sherpa_backends import SAMPLE_RATE, UtteranceBackend  # noqa: E402

NAME = "sensevoice"
MODEL_DIR = HERE / "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17"


def add_args(p):
    p.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    p.add_argument("--language", default="ko", help="ko, zh, en, ja, yue or auto")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--no-itn", action="store_true", help="disable inverse text normalization")
    p.add_argument("--vad-rms", type=float, default=0.012, help="speech start/stop RMS threshold")
    p.add_argument("--silence-sec", type=float, default=0.6, help="silence that ends an utterance")
    p.add_argument("--max-sec", type=float, default=8.0, help="force an utterance end after this long")
    p.add_argument("--partial-sec", type=float, default=1.0, help="partial refresh interval")
    p.add_argument("--stt-chunk", type=int, default=3200, help="samples per mic chunk (16 kHz)")
    p.add_argument("--audio-queue", type=int, default=40)


def load(args):
    import sherpa_onnx
    d = args.model_dir
    model = d / "model.int8.onnx"
    if not model.exists():
        raise FileNotFoundError(f"SenseVoice model not found: {model}")
    return sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=str(model), tokens=str(d / "tokens.txt"), num_threads=args.threads,
        language="" if args.language == "auto" else args.language, use_itn=not args.no_itn)


def make_backend(recognizer, args):
    def recognize(samples):
        stream = recognizer.create_stream()
        stream.accept_waveform(SAMPLE_RATE, samples)
        recognizer.decode_stream(stream)
        return stream.result.text

    return UtteranceBackend(recognize, args.vad_rms, args.silence_sec, args.max_sec, args.partial_sec)


if __name__ == "__main__":
    oled_common.run(sys.modules[__name__])
