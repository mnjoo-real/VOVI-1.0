"""Laptop microphone -> streaming Korean zipformer (sherpa-onnx) -> transcript on OLED2.

A true streaming model: the text grows while you speak and is finalized when
sherpa-onnx detects the end of an utterance.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import oled_common  # noqa: E402
from sherpa_backends import StreamingBackend  # noqa: E402

NAME = "zipformer"
MODEL_DIR = HERE / "sherpa-onnx-streaming-zipformer-korean-2024-06-16"


def add_args(p):
    p.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--endpoint-silence", type=float, default=0.8,
                   help="trailing silence (s) after speech that finalizes an utterance")
    p.add_argument("--max-utterance", type=float, default=15.0,
                   help="force a final after this many seconds of continuous speech")
    p.add_argument("--stt-chunk", type=int, default=1600, help="samples per mic chunk (16 kHz)")
    p.add_argument("--audio-queue", type=int, default=100)


def _pick(d: Path, part: str) -> Path:
    """int8 file if present, else the float one."""
    found = sorted(d.glob(f"{part}*.int8.onnx")) or sorted(d.glob(f"{part}*.onnx"))
    if not found:
        raise FileNotFoundError(f"no {part}*.onnx in {d}")
    return found[0]


def load(args):
    import sherpa_onnx
    d = args.model_dir
    if not (d / "tokens.txt").exists():
        raise FileNotFoundError(f"tokens.txt missing in {d} (download may still be unpacking)")
    return sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=str(d / "tokens.txt"), encoder=str(_pick(d, "encoder")),
        decoder=str(_pick(d, "decoder")), joiner=str(_pick(d, "joiner")),
        num_threads=args.threads, sample_rate=16000, enable_endpoint_detection=True,
        decoding_method="greedy_search", rule1_min_trailing_silence=2.4,
        rule2_min_trailing_silence=args.endpoint_silence,
        rule3_min_utterance_length=args.max_utterance)


def make_backend(recognizer, args):
    return StreamingBackend(recognizer)


if __name__ == "__main__":
    oled_common.run(sys.modules[__name__])
