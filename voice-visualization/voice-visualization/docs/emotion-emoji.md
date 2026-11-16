# Emotion-integrated Ahn: SER + NLP → Emoji

## Recorded speech_full + raw VA preview

`/frontend/va-replay.html` plays the real `data/audio/speech_full.wav` with the
canonical `speech_full_timeline.json` through the unchanged Ahn renderer. It
displays the cached 3-second/1-second-hop raw V/A from
`fine tuning/results/speech-full-va/raw_va_windows.jsonl` on the audio clock.
The first-speech button seeks to the actual first segment and starts playback.
Only observations whose windows have ended are displayed; backward seeks
reconstruct the corresponding value. Missing/silent/error windows show no VA.

This is recorded replay, not streaming microphone inference. It does not apply
uncalibrated survey geometry or assign new emoji labels. The existing emoji
recognition/presentation path is unchanged. Run `python scripts/serve.py --port 8003`
from the repository root, then open `http://127.0.0.1:8003/frontend/va-replay.html`.
The original audio, caption timeline and VA cache must remain in their paths.

This is a VoVi extension. Ahn et al.'s uploaded paper defines speech-style
visualization; it does not define this multimodal emotion detector. Emotion is
stored separately from canonical text, acoustic pitch colors, boldness and style
punctuation. All visualization conditions use the same ASR output.

## Implemented model

Raw 16kHz utterance audio → fine-tuned Korean wav2vec2-XLSR → 1024-dimensional
mean-pooled acoustic representation. The same finalized ASR text → frozen
KLUE-RoBERTa-large → 1024-dimensional attention-mask mean representation. The
concatenated representations enter a **trained** four-class fusion MLP. All
checkpoint tensors load strictly; runtime does not download or execute remote
model code. Encoders/heads are loaded once and reused. Device `auto` selects
CUDA when available, otherwise CPU.

Sources: [Korean audio model](https://huggingface.co/furence-ai/korean-ser-wav2vec2-xlsr-4class),
[trained fusion head](https://huggingface.co/furence-ai/korean-ser-wav2vec2-xlsr-4class-fusion-head),
[author's inference reference](https://github.com/furence-ai/Korean-SER-Benchmark/blob/main/scripts/infer_fusion.py).
The author reports higher benchmark macro-F1 for fusion than audio alone on their
test split. That result does **not** establish improved accuracy on VoVi lectures,
microphone recordings or ASR errors. Our cached checkpoint declares the acoustic
head `official-frame-mlp`; we use its actual metadata/tensors rather than inferring
the architecture from model-card prose.

| Finalized label | Emoji |
| --- | --- |
| happy | 😄 (`grinning_smiling_eyes`) |
| sad | 😢 (`crying`) |
| angry | 😡 (`angry`) |
| neutral | 😐 (`neutral`) |
| uncertain, missing models, inference failure, too short/long, silent | none |

One emoji is centered above the caption in `Ahn + Emotion → Emoji`.
The final survey-version Twemoji 14.0.2 SVGs are served locally with attribution.
The UI defaults to neutral and holds the previous emoji through missing/uncertain
results. UI defaults remain distinct from actual accepted neutral predictions.
See [confirmed structure integration](final-emoji-pipeline.md) for the current
eight-role registry, provisional four-class mapping and recognition limitations.
It is not repeated on every syllable or word. Original Ahn formatting remains
identical; Only STT and Ahn alone never acquire emotion markers. Screen readers
receive a Korean description identifying the emotion as an estimate.

The default score cutoff is 0.65 and the top-two margin cutoff is 0.15; these are
provisional display rules. Softmax scores are **not calibrated confidence or
ground-truth correctness**. There is no emoji for unfinished partial hypotheses.
Emoji selection runs only on finalized utterances and never performs another STT
pass. Over-10-second replay segments are suppressed rather than fusing truncated
audio with a mismatched full transcript. Text uses the model's 64-token limit.

Diagnostics/export store all fusion scores, audio-only scores, selected/candidate
labels, suppression status, processing time and model provenance. The NLP branch
here is an encoder, not a separately trained text emotion classifier. Consequently
we do not invent text-only probabilities. A formal three-way accuracy comparison
requires a trained text-only head and genuine labeled data.

## Live use

Model weights were explicitly downloaded under ignored `data/models/`.
To prepare them in a new local or GPU runtime:

```powershell
.\.venv\Scripts\python.exe scripts/prepare_emotion_models.py
```

Then start the server:

```powershell
.\.venv\Scripts\python.exe scripts/serve_live.py --port 8001
```

Open `http://127.0.0.1:8001/frontend/live.html`. Select **Ahn + Emotion → Emoji**,
enable **음성·자막 감정 분석**, then start the microphone. Selecting the emoji
condition before starting also checks the analysis option. During a session the
analysis option is fixed, while visualization conditions remain switchable using
the same caption clock. Missing models are reported; captioning still works.
Models add memory/latency, so analysis is opt-in rather than charged to plain Ahn
sessions. No microphone audio or transcript is sent to a hosted emotion API.

`config/emotion.yaml` controls model directory, device, duration/silence bounds and
display thresholds. Roughly 2.6GB of model weights are downloaded. The acquisition
manifest records resolved revisions and acoustic/fusion SHA-256 values. The
acoustic model uses Apache-2.0; the fusion model card identifies inherited
CC BY-SA 4.0 terms through KLUE-RoBERTa. Model files remain outside version control;
retain source attribution and review these model terms before redistribution.

## Recorded replay

Create an enriched copy from the original transcript/audio:

```powershell
.\.venv\Scripts\python.exe scripts/enrich_emotions.py `
  --timeline data/processed/sample_timeline.json `
  --audio data/audio/korean_sample.wav `
  --output data/processed/sample_final_emoji_timeline.json
```

Open `/frontend/?timeline=../data/processed/sample_final_emoji_timeline.json` and select
the emoji condition. Predictions reside only in `metadata.emotion.segments`, keyed
by canonical segment ID; words, times, styles, normalization and transcripts stay
unchanged. The copied JSON keeps the source audio reference valid. Optional
`--limit` marks diagnostic subset coverage explicitly. Original research review
annotations and Milestone 6.5 acceptance state remain unchanged.

## Evidence

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_emotion tests.test_live_server -v
node --test tests/*.cjs
.\.venv\Scripts\python.exe scripts/check_foundation_browser.py --emotion
.\.venv\Scripts\python.exe scripts/benchmark_emotion.py
```

The browser check uses explicitly synthetic audio, ASR, pitch and fusion outputs;
actual worklet transport, condition switching, emoji DOM and restart are checked.
`emotion_real_model_report.json` records real-model inference using an existing
Korean recording and its canonical transcript, plus a changed-text probe to verify
the fusion input affects output. It has no human emotion labels and accepts no
accuracy claim. Initial CPU inference on a 2.9-second utterance took approximately
3.0 seconds after loading; the full live pipeline adds its existing STT/alignment
cost. Low latency and perceptual emotion accuracy remain to be measured.

`notebooks/emotion_gpu.ipynb` prepares and benchmarks this same model on a
GPU-enabled Colab notebook kernel in VS Code. The project must be uploaded into
that remote runtime. This notebook has not been executed on Colab here and does
not route the local microphone to Colab; that requires a separate transport.
