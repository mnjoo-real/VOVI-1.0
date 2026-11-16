"""SenseVoiceSmall (HuggingFace: FunAudioLLM/SenseVoiceSmall) 단독 구동 테스트.

사용: .venv\\Scripts\\python.exe run_sensevoice.py [wav경로]
wav가 없으면 모델 저장소에 포함된 예제(example/ko.mp3)를 사용한다.
출력: 전사 텍스트 + 감정 태그(HAPPY/SAD/ANGRY/NEUTRAL/FEARFUL/DISGUSTED/SURPRISED).
"""
from __future__ import annotations
import sys
import time
from pathlib import Path

from huggingface_hub import snapshot_download
from funasr import AutoModel
from funasr.utils.postprocess_utils import rich_transcription_postprocess

REPO = "FunAudioLLM/SenseVoiceSmall"
HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE / "model"

# SenseVoice 감정 태그 -> VoVi OLED1 라벨 (CPU/pc/render.py의 _face 기준)
TAG_TO_VOVI = {
    "HAPPY": "happiness", "SAD": "sadness", "ANGRY": "angry", "NEUTRAL": "neutral",
    "FEARFUL": "fear", "DISGUSTED": "disgust", "SURPRISED": "surprise",
}

# VoVi 라벨 -> OLED1에 표시할 이모지
VOVI_EMOJI = {
    "happiness": "😊", "angry": "😡", "disgust": "😤", "fear": "😱",
    "neutral": "😐", "sadness": "😔", "surprise": "😮",
}


def main() -> None:
    snapshot_download(REPO, local_dir=MODEL_DIR)
    # trust_remote_code: HF 저장소의 model.py를 사용 (funasr 내장 SenseVoiceSmall로 대체되므로 필요 시 제거 가능)
    model = AutoModel(model=str(MODEL_DIR), device="cpu", disable_update=True)
    wav = sys.argv[1] if len(sys.argv) > 1 else str(MODEL_DIR / "example" / "ko.mp3")
    t = time.perf_counter()
    res = model.generate(input=wav, language="auto", use_itn=True, batch_size_s=60)
    dt = time.perf_counter() - t
    raw = res[0]["text"]  # 예: "<|ko|><|HAPPY|><|Speech|><|withitn|>안녕하세요"
    print("raw  :", raw)
    print("text :", rich_transcription_postprocess(raw))
    tags = [t for t in TAG_TO_VOVI if f"<|{t}|>" in raw]
    label = TAG_TO_VOVI[tags[0]] if tags else "neutral"
    print("emotion:", tags[0] if tags else "(none)", "->", label, VOVI_EMOJI[label])
    print(f"latency: {dt:.2f}s")


if __name__ == "__main__":
    main()
