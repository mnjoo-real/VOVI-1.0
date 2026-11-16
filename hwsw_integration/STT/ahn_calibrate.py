"""Record a speaker's neutral baseline for the Ahn speech style (and later SER).

Shows ten plain declarative sentences one at a time. Read each in your normal voice, without
stretching, stressing or pausing. Each reading goes through the same STT as the live run (word
times), its Ahn measurements (syllable length, pitch, loudness, gaps) go into the baseline, and the
audio is kept. The result, STT/speakers/<name>.json, is used with `--ahn-speaker <name>`.

    .venv\\Scripts\\python.exe STT\\ahn_calibrate.py --name minjoo              (ReturnZero, default)
    .venv\\Scripts\\python.exe STT\\ahn_calibrate.py --name minjoo --engine sensevoice
    .venv\\Scripts\\python.exe STT\\ahn_calibrate.py --name minjoo --play     (listen to the saved readings)
While recording, press p after a reading to hear it before saving it.
"""
from __future__ import annotations

import argparse
import asyncio
import queue
import sys
import time
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for path in (HERE, ROOT, ROOT / "CPU", HERE / "returnzero", HERE / "SenseVoiceSmall"):
    sys.path.insert(0, str(path))

import ahn_live  # noqa: E402

RATE = 16000
# Plain declaratives: no numbers, loanwords or names (spelling variants would break word timing),
# varied consonants/vowels, 6-8 words (~3-4 s) each, ~70 words in total (Ahn warm-up needs 20).
SENTENCES = [
    "오늘 아침에는 하늘이 맑아서 공원을 천천히 걸었습니다",
    "저는 매일 저녁 가족과 함께 식사를 하고 있습니다",
    "도서관에서 빌린 책을 내일까지 반납해야 합니다",
    "이 안경은 소리가 나는 방향을 화면에 보여 줍니다",
    "버스를 타고 학교에 가는 길에 친구를 만났습니다",
    "새로운 프로그램을 설치하고 설정을 다시 확인했습니다",
    "주말에는 집에서 음악을 들으며 조용히 쉬는 편입니다",
    "회의 자료는 오늘 오후에 메일로 보내 드리겠습니다",
    "창문을 열어 두면 시원한 바람이 들어옵니다",
    "우리는 다음 주에 새로운 실험을 시작할 예정입니다",
]


# Acted emotion readings for the speaker's personal SER model (--emotion). The words match the
# emotion so it is easy to act; five per emotion. Neutral = the plain SENTENCES above.
EMOTION_SENTENCES = {
    "angry": ["몇 번을 말해야 알아듣는 거예요", "지금 장난하는 거야 정말 화가 나네",
              "약속을 또 어기다니 이번엔 그냥 못 넘어가", "왜 내 물건을 허락도 없이 가져갔어",
              "이렇게 무책임하게 일을 처리하면 어떡해"],
    "happiness": ["와 정말 합격했어 너무 기뻐요", "오늘 선물 받았는데 진짜 마음에 들어",
                  "드디어 방학이다 너무 신난다", "다 같이 모이니까 정말 행복하다",
                  "생각보다 훨씬 맛있어서 기분이 좋아요"],
    "sadness": ["오랫동안 키우던 강아지가 떠났어요", "열심히 준비했는데 결국 떨어졌어",
                "친한 친구가 멀리 이사를 가서 너무 쓸쓸해", "아무도 내 마음을 몰라주는 것 같아",
                "그때 더 잘해 줄 걸 정말 후회돼"],
    "fear": ["방금 밖에서 이상한 소리가 들렸어", "누가 계속 따라오는 것 같아 무서워",
             "불이 갑자기 다 꺼졌어 어떡하지", "높은 곳에 올라오니까 다리가 떨려요",
             "혹시 큰일이 생긴 건 아니겠지"],
    "surprise": ["어 너 언제 왔어 깜짝 놀랐잖아", "정말 이게 다 공짜라고요",
                 "와 벌써 이렇게 시간이 지났어", "설마 네가 이걸 혼자 다 만든 거야",
                 "갑자기 눈이 이렇게 많이 왔다고"],
    "disgust": ["으 이게 무슨 냄새야 너무 역겨워", "음식에서 머리카락이 나왔어 진짜 싫다",
                "그런 거짓말을 아무렇지 않게 하다니 정말 별로야", "쓰레기를 길에 그냥 버리는 사람 너무 싫어",
                "벌레가 기어 다니는 거 생각만 해도 끔찍해"],
}
# Second round for the emotions the personal model confused (angry / fear / disgust): used once the
# first five of an emotion exist, so new recordings are added instead of overwriting.
EMOTION_SENTENCES_MORE = {
    "angry": ["그만 좀 하라고 했잖아 진짜 짜증 나", "도대체 누가 이렇게 엉망으로 해 놨어",
              "내 말을 끝까지 듣지도 않고 끊지 마", "또 늦었어 이번이 몇 번째인지 알아",
              "이건 정말 참을 수가 없어 당장 사과해"],
    "fear": ["저기 어두운 데 뭔가 움직였어", "심장이 너무 빨리 뛰어서 숨이 막혀",
             "엘리베이터가 갑자기 멈췄어 어떡해", "제발 아무 일도 없었으면 좋겠어",
             "밤길에 혼자 걷는 게 너무 무서워"],
    "disgust": ["썩은 음식 냄새가 진동을 해 토할 것 같아", "화장실이 너무 더러워서 들어갈 수가 없어",
                "남의 걸 몰래 훔쳐 가다니 정말 한심하다", "끈적끈적한 게 손에 묻었어 으 찝찝해",
                "그런 말을 아무렇지 않게 하는 게 너무 불쾌해"],
    "happiness": ["우리 팀이 이겼어 진짜 최고야", "오랜만에 친구를 만나서 너무 반가웠어",
                  "칭찬을 받으니까 하루 종일 기분이 좋아", "내일 여행 간다니 벌써 설레",
                  "이렇게 예쁜 꽃을 받다니 정말 고마워"],
    "sadness": ["비가 오니까 괜히 마음이 울적해", "다들 떠나고 나 혼자 남은 것 같아",
                "아끼던 반지를 잃어버려서 너무 속상해", "이제 다시는 그때로 돌아갈 수 없겠지",
                "열심히 했는데 아무도 알아주지 않아서 서운해"],
    "surprise": ["헉 이게 정말 너 혼자 한 거라고", "어 여기서 너를 만날 줄은 몰랐어",
                 "세상에 이렇게 큰 케이크는 처음 봐", "뭐라고 벌써 끝났다는 거야",
                 "와 문을 열었더니 다들 숨어 있었네"],
}
EMOTION_KO = {"angry": "화남", "happiness": "기쁨", "sadness": "슬픔", "fear": "두려움",
              "surprise": "놀람", "disgust": "혐오"}


def record_emotion(name: str, emotion: str, threshold: float, silence_sec: float):
    """Record acted readings of one emotion (no STT, no Ahn baseline change) and list them in the profile."""
    import json
    folder = ahn_live.SPEAKER_DIR / name.lower() / emotion
    folder.mkdir(parents=True, exist_ok=True)
    existing = sorted(folder.glob("*.wav"))
    start = max([int(f.stem) for f in existing if f.stem.isdigit()], default=0)  # add, never overwrite
    pool = EMOTION_SENTENCES[emotion] + EMOTION_SENTENCES_MORE.get(emotion, [])
    sentences = [pool[(start + k) % len(pool)] for k in range(len(EMOTION_SENTENCES[emotion]))]
    readings = []
    if existing:
        print(f"\n이미 {len(existing)}개가 있습니다. {start + 1}번부터 이어서 저장합니다.")
    print(f"\n'{EMOTION_KO[emotion]}' 감정을 실제로 느끼는 것처럼 연기하면서 읽어 주세요.\n")
    for index, sentence in enumerate(sentences, start + 1):
        while True:
            print(f"[{EMOTION_KO[emotion]} {index}/{start + len(sentences)}] {sentence}", flush=True)
            samples = record_utterance(threshold, silence_sec)
            print(f"   녹음 {len(samples) / RATE:.1f}초")
            answer = ""
            while True:
                answer = input("   Enter = 저장, p = 다시 듣기, r = 다시 읽기: ").strip().lower()
                if answer != "p":
                    break
                play(samples)
            if answer != "r":
                break
        file = folder / f"{index:02d}.wav"
        with wave.open(str(file), "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(RATE)
            out.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
        readings.append({"sentence": sentence, "audio": f"{name.lower()}/{emotion}/{file.name}"})
        print()
    path = ahn_live.profile_path(name)
    profile = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"speaker": name}
    profile.setdefault("emotion_readings", {}).setdefault(emotion, []).extend(readings)
    path.write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"저장: {folder} ({len(readings)}개). 모든 감정을 녹음한 뒤 SER/ser_speaker_profile.py --name {name} 을 실행하세요.")


def record_script(name: str, script: Path, repeat: int, threshold: float, silence_sec: float):
    """Record the user's own "emotion|sentence" lines (e.g. the demo script) for the personal SER model.
    Each emotion's files are appended to STT/speakers/<name>/<emotion>/ (neutral -> neutral/, which feeds
    the SER model only; the Ahn baseline stays the plain sentences)."""
    import json
    lines = []
    for raw in script.read_text(encoding="utf-8").splitlines():
        raw = raw.strip()
        if not raw or raw.startswith("#"):
            continue
        emotion, _, sentence = raw.partition("|")
        emotion = emotion.strip().lower()
        if emotion not in ("neutral", *EMOTION_SENTENCES) or not sentence.strip():
            sys.exit(f"bad line in {script}: {raw!r} (use emotion|sentence)")
        lines.append((emotion, sentence.strip()))
    total, done = len(lines) * repeat, 0
    path = ahn_live.profile_path(name)
    profile = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"speaker": name}
    print(f"\n{len(lines)}문장 x {repeat}회 = {total}개를 녹음합니다. 시연 때처럼 감정을 담아 읽어 주세요.\n")
    for round_ in range(repeat):
        for emotion, sentence in lines:
            done += 1
            folder = ahn_live.SPEAKER_DIR / name.lower() / emotion
            folder.mkdir(parents=True, exist_ok=True)
            index = max([int(f.stem) for f in folder.glob("*.wav") if f.stem.isdigit()], default=0) + 1
            while True:
                label = "평소 말투" if emotion == "neutral" else EMOTION_KO[emotion]
                print(f"[{done}/{total}] ({label}) {sentence}", flush=True)
                samples = record_utterance(threshold, silence_sec)
                print(f"   녹음 {len(samples) / RATE:.1f}초")
                answer = ""
                while True:
                    answer = input("   Enter = 저장, p = 다시 듣기, r = 다시 읽기, s = 건너뛰기: ").strip().lower()
                    if answer != "p":
                        break
                    play(samples)
                if answer != "r":
                    break
            if answer == "s":
                print()
                continue
            file = folder / f"{index:02d}.wav"
            with wave.open(str(file), "wb") as out:
                out.setnchannels(1)
                out.setsampwidth(2)
                out.setframerate(RATE)
                out.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
            profile.setdefault("emotion_readings", {}).setdefault(emotion, []).append(
                {"sentence": sentence, "audio": f"{name.lower()}/{emotion}/{file.name}", "source": script.name})
            path.write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")  # keep progress
            print()
    print(f"완료. 이제 SER/ser_speaker_profile.py --name {name} 로 개인화 모델을 다시 학습하세요.")


def record_utterance(threshold: float, silence_sec: float, max_sec: float = 15.0) -> np.ndarray:
    """Block until one utterance is spoken: starts above `threshold` RMS, ends after the silence."""
    import sounddevice as sd
    chunks: queue.Queue[np.ndarray] = queue.Queue()
    block = 1600  # 0.1 s
    with sd.InputStream(samplerate=RATE, channels=1, dtype="float32", blocksize=block,
                        callback=lambda data, frames, t, status: chunks.put(data[:, 0].copy())):
        preroll, buf, silent, speaking = [], [], 0, False
        while True:
            chunk = chunks.get()
            loud = float(np.sqrt(np.mean(chunk * chunk))) >= threshold
            if not speaking:
                preroll = (preroll + [chunk])[-3:]
                if loud:
                    speaking, buf = True, list(preroll)
                    print("   (듣는 중...)", flush=True)
                continue
            buf.append(chunk)
            silent = 0 if loud else silent + len(chunk)
            if silent >= silence_sec * RATE or len(buf) * block >= max_sec * RATE:
                return np.concatenate(buf)


def play(samples: np.ndarray):
    import sounddevice as sd
    print(f"   재생 중 ({len(samples) / RATE:.1f}초)...", flush=True)
    sd.play(samples, RATE)
    sd.wait()


def play_saved(name: str):
    """Play back the saved readings of a profile, in order, with their sentences."""
    import json
    folder = ahn_live.SPEAKER_DIR / name.lower()
    files = sorted(folder.glob("*.wav"))
    if not files:
        sys.exit(f"저장된 녹음이 없습니다: {folder}")
    sentences = {}
    profile = ahn_live.profile_path(name)
    if profile.exists():
        for reading in json.loads(profile.read_text(encoding="utf-8")).get("readings", []):
            sentences[Path(reading["audio"]).name] = reading
    for file in files:
        with wave.open(str(file)) as audio:
            samples = np.frombuffer(audio.readframes(audio.getnframes()), "<i2").astype(np.float32) / 32768
        reading = sentences.get(file.name, {})
        print(f"[{file.stem}] {reading.get('sentence', '')}\n   인식: {reading.get('recognized', '?')}")
        play(samples)


def noise_threshold(seconds: float = 1.5) -> float:
    import sounddevice as sd
    print(f"주변 소음을 {seconds:g}초 재는 중입니다. 조용히 해 주세요...", flush=True)
    audio = sd.rec(int(seconds * RATE), samplerate=RATE, channels=1, dtype="float32")
    sd.wait()
    noise = float(np.sqrt(np.mean(audio[int(0.3 * RATE):] ** 2)))
    threshold = max(0.004, 3 * noise)
    print(f"   소음 RMS {noise:.4f} -> 발화 감지 기준 {threshold:.4f}")
    return threshold


class ReturnZeroWords:
    def __init__(self):
        import rtzr_oled2
        self.rtzr = rtzr_oled2
        self.tokens, self.url = rtzr_oled2.load(SimpleNamespace(rtzr_itn="true", rtzr_disfluency_filter="false"))

    def __call__(self, samples: np.ndarray):
        async def run():
            session = self.rtzr.StreamingSession(self.url, self.tokens.get(), lambda text, final: None)
            for i in range(0, len(samples), 1600):
                session.send(samples[i:i + 1600])
            session.finish()
            await session.task
            return " ".join(session.finals), session.words
        return asyncio.run(run())


class SenseVoiceWords:
    def __init__(self):
        import sherpa_onnx
        from Ahn.sensevoice import words_from_sensevoice
        import stt_oled2
        self.words_from = words_from_sensevoice
        d = stt_oled2.MODEL_DIR
        self.recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(d / "model.int8.onnx"), tokens=str(d / "tokens.txt"), num_threads=4, language="ko",
            use_itn=True)

    def __call__(self, samples: np.ndarray):
        stream = self.recognizer.create_stream()
        stream.accept_waveform(RATE, samples)
        self.recognizer.decode_stream(stream)
        result = stream.result
        return result.text, self.words_from(list(result.tokens), list(result.timestamps), len(samples) / RATE)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="speaker profile name, e.g. minjoo")
    parser.add_argument("--engine", choices=["returnzero", "sensevoice"], default="returnzero",
                        help="use the same STT as the live run (word times differ between engines)")
    parser.add_argument("--silence-sec", type=float, default=0.8, help="silence that ends a reading")
    parser.add_argument("--vad-rms", type=float, help="speech threshold; default = 3 x measured room noise")
    parser.add_argument("--play", action="store_true", help="only play back this profile's saved readings")
    parser.add_argument("--emotion", choices=["neutral", *EMOTION_SENTENCES], default="neutral",
                        help="neutral (default) = plain sentences for the Ahn + SER baseline; any other = "
                             "five acted sentences for the speaker's personal SER model (no STT needed)")
    parser.add_argument("--script", type=Path, help='your own "emotion|sentence" lines, e.g. STT/speakers/demo_script.txt')
    parser.add_argument("--repeat", type=int, default=1, help="--script: read every line this many times")
    args = parser.parse_args()
    if args.play:
        return play_saved(args.name)
    if args.script:
        return record_script(args.name, args.script, max(1, args.repeat), args.vad_rms or noise_threshold(),
                             args.silence_sec)
    if args.emotion != "neutral":
        return record_emotion(args.name, args.emotion, args.vad_rms or noise_threshold(), args.silence_sec)

    words_of = ReturnZeroWords() if args.engine == "returnzero" else SenseVoiceWords()
    threshold = args.vad_rms or noise_threshold()
    styler = ahn_live.make_styler(None)  # session-default quantiles; only the history is kept
    audio_dir = ahn_live.SPEAKER_DIR / args.name.lower()
    audio_dir.mkdir(parents=True, exist_ok=True)
    readings, origin = [], 0.0
    print("\n각 문장을 평소 말투로, 늘이거나 강조하거나 중간에 쉬지 말고 읽어 주세요.\n")
    for index, sentence in enumerate(SENTENCES, 1):
        while True:
            print(f"[{index}/{len(SENTENCES)}] {sentence}", flush=True)
            samples = record_utterance(threshold, args.silence_sec)
            text, words = words_of(samples)
            print(f"   인식: {text or '(없음)'}  ({len(words)}단어, {len(samples) / RATE:.1f}초)")
            if not words:
                print("   단어 시각을 받지 못했습니다. 다시 읽어 주세요.\n")
                continue
            answer = ""
            while True:
                answer = input("   Enter = 저장, p = 다시 듣기, r = 다시 읽기: ").strip().lower()
                if answer != "p":
                    break
                play(samples)
            if answer != "r":
                break
        ahn_live.begin_utterance(styler)  # no gap from the previous sentence
        styler.process_utterance(words, samples, origin=origin)
        origin += len(samples) / RATE + 1.0
        name = f"{index:02d}.wav"
        with wave.open(str(audio_dir / name), "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(RATE)
            out.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
        readings.append({"sentence": sentence, "recognized": text, "words": len(words), "audio": f"{audio_dir.name}/{name}"})
        print()

    history = styler.styles.history
    path = ahn_live.save_profile(args.name, styler, engine=args.engine, vad_rms=threshold, readings=readings,
                                 note="neutral read speech; audio kept for a future SER neutral baseline")
    print(f"저장: {path}")
    print("   측정 수: " + ", ".join(f"{k} {len(history[k])}" for k in ahn_live.HISTORY_KEYS))
    if history["pitch"]:
        print(f"   음높이 중앙값 {np.median(history['pitch']):.0f}Hz, 음절 길이 중앙값 {np.median(history['duration']):.3f}s")
    print(f"실행: 0_RUN\\run_stt_ser.cmd --engine {args.engine} --ahn-speaker {args.name.lower()} ...")


if __name__ == "__main__":
    main()
