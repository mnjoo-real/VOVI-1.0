# Final survey structure → caption emoji

## Current provider: trained seven-emotion head (2026-10-15)

The user deferred actual general-listener/DHH suitability evaluation to **future work**.
Prepared study assets are preserved with zero human responses; they are not evidence
that any speech-to-emoji rule has been validated.

The default `config/emotion.yaml` provider is now `embedding_ser`: pinned frozen
audEERING encoder → full-utterance mean-pooled 1024-D embedding → train-only scaler
→ genuinely trained 64-unit Tanh seven-label head. Encoder weights were not fine-tuned.
The dev-selected embedding-only head is used for input simplicity; no new test-driven
threshold tuning or claimed winner across feature modes is introduced.

| Corpus label | Provisional display | Basis / limitation |
|---|---|---|
| happiness | 😄 grinning_smiling_eyes | Broad positive expression; no intensity subtype inferred |
| sadness | 😢 crying | Semantic expression of sadness; not validation that every sad utterance implies crying |
| angry | 😡 angry | Semantic category correspondence |
| neutral | 😐 neutral | Accepted neutral evidence; distinct from UI default/held state |
| fear | 😰 anxious_sweat | Provisional anxious/fearful expression |
| surprise | 😮 open_mouth | Provisional surprised expression |
| disgust | suppressed | No corresponding confirmed emoji; never converted to angry or neutral |

`config/ser-emoji-mapping.json` is the policy source. This run uses six of the eight
confirmed assets. 😌 and 😍 stay in the confirmed structure but are not inferred by
this model. Survey VA is descriptive context, not a fitted mapping or arousal snapping.
All seven probabilities remain intact. The existing confidence=0.65 and margin=0.15
cutoffs are uncalibrated engineering values; they are not chosen from this recording.
Low confidence, unsupported classes and failures never manufacture a neutral prediction.

Live loading uses `backend.emotion.load_emotion_provider`; the old audio+text model
remains available through `provider: korean_fusion`. Presentation/replay resolves
the explicit `vovi-seven-emotion-soft-labels` label space with the same JSON policy.
The indicator may hold an old/default emoji without claiming fresh emotion evidence.

The optional full-recording replay-copy command targets
`data/processed/speech_full_embedding_ser_timeline.json`. It reuses canonical
STT/CTC/acoustic styling and adds new SER inference to 471 segments. It writes the
final timeline only when complete and keeps a resumable .ser-cache.json while
running. A partial cache is not a completed whole-recording result.
The distinct recorded-input benchmark reruns real STT, CTC alignment,
acoustic/style mapping and SER through LiveSession; recorded arrivals are not
microphone or network latency verification. See the execution report for the
actual recording and duration tested locally.

```powershell
.venv/Scripts/python.exe scripts/serve_live.py --port 8004
```

Current real-result diagnostic replay (62.72 seconds, 12 segments; canonical
STT/alignment reused):
`http://127.0.0.1:8004/frontend/?timeline=../data/processed/speech_embedding_ser_diagnostic_timeline.json`.
The optional whole-recording enrichment has 12/471 results cached locally and is not complete.
The complete `speech_full_embedding_ser_timeline.json` must not be claimed or opened
until its enrichment command finishes. The successful end-to-end CPU test reran
all stages on the entire 15.872-second korean_sample.wav: two final captions, both
uncertain and therefore no newly selected emoji, RTF 17.58 (not real-time).
Full-audio GPU notebook: **`notebooks/full_audio_embedding_ser_gpu.ipynb`** (the entire
1027.09-second original audio and trained head bundled). The separate
`notebooks/full_pipeline_embedding_ser_gpu.ipynb` uses a 45.06-second excerpt.
Both download pinned encoder/STT/CTC models explicitly and persist detailed reports
to Drive's `0_VOVI/fine tuning/provisional-full-pipeline-2026-10-15/`.
Existing executed notebooks and historical reports are preserved.

## Historical four-class provider and integration notes

The source of truth is the adjacent `emotion-survey/emotion-survey` repository's
`results/final-emoji-structure-2026-10-15.json` and final report.
`src/data/vovi-emojis.ts` now exports the same confirmed eight-item design.
The exact confirmed JSON is imported into `config/emoji-structure.json`; its
source SHA is in `config/emoji-structure-provenance.json`. The browser catalog
is generated from this file. The survey collection protocol and 20 stimuli remain unchanged.

The 2026-10-15 decision supersedes the six-role design: baseline 😢·😐·😌,
middle 😰·😄, high 😡·😮·😍. `neutral_relative` retains observed survey coordinates
and CIs and supplies all product coordinates. The three groups are qualitative;
they do not assign shared A values or strictly ordered measured bands.
In particular 😮 retains observed A=0.389 despite its high-group membership.
No snapped design coordinates or numeric tier heights are stored or applied.

Live pipeline: browser microphone → mono 16k PCM → shared faster-whisper STT →
Ahn syllable/acoustic mapping + Korean wav2vec2 SER/KLUE text encoder/trained
fusion → confidence/margin suppression → final asset selection → caption SVG.
Emotion metadata, original scores, selection policy and source versions are
exported with the finalized event. Replay consumes the same emotion side channel.
Only STT and Ahn alone do not display emotion markers.

| ID | Asset | Current recognition coverage |
| --- | --- | --- |
| neutral | 😐 | neutral → neutral |
| angry | 😡 | angry → angry |
| heart_eyes | 😍 | Requires a different trained/calibrated predictor |
| grinning_smiling_eyes | 😄 | happy → grinning_smiling_eyes |
| relieved | 😌 | Requires a different trained/calibrated predictor |
| crying | 😢 | sad → crying |
| anxious_sweat | 😰 | Requires a different trained/calibrated predictor |
| open_mouth | 😮 | Requires a different trained/calibrated predictor |

Four-class selection is a **provisional engineering presentation policy**, not
a survey-validated emotion rule. The 40-session survey measures perceived emoji
VA positions, not speech/text emotion labels. Its relative coordinate range is
[-2,2] and classification thresholds are explicitly null. No nearest-centroid
classification, fabricated VA, or confidence-to-arousal conversion is used.
Happy confidence means class certainty, not intensity. 😐 is displayed only for
accepted neutral in recognition metadata. The user subsequently selected a UI
default of 😐: the separate centered indicator above the caption starts neutral,
changes on accepted finalized predictions, and holds its previous state through
uncertainty, silence or failure. This default does not assert a neutral prediction.
Starting a new microphone session resets it; replay seeking reconstructs history
from the audio clock. Only the emoji condition shows the indicator. Caption spans
are unchanged. Existing confidence/margin cutoffs are provisional and remain
unchanged until future threshold calibration; no fine-tuning is performed here.

`backend.emoji_structure.eight_role_decision(scores, config, provider=...)` accepts
eight-role probabilities with provider provenance, validates exact IDs and finite
normalized probabilities, applies the confidence/margin policy, and emits the
same `emoji_selection` contract. It is an adapter, **not a trained model**.
A genuine provider can return this contract from `models.emotion.analyze(audio,
finalized_text)` without changing LiveSession or the frontend. Automatic
recognition of all eight roles remains pending a suitable predictor and labeled
speech/text evaluation data. Superseded `vovi-six-roles` outputs are suppressed.
Synthetic eight-role tests establish rendering only.

All eight images are unmodified, locally hosted Twemoji 14.0.2 (the survey version).
CC BY 4.0 license, attribution and source SHA manifests are in
`frontend/assets/twemoji-14.0.2/`. Asset failures do not substitute a different OS
emoji font. Original Ahn renderer bytes and Milestone 6.5 acceptance remain intact.

## Run

```powershell
.venv/Scripts/python.exe scripts/serve_live.py --port 8003
```

Open `http://127.0.0.1:8003/frontend/live.html`, select **Ahn + Emotion → Emoji**,
then start the microphone. The already prepared local model cache is used.
This is local processing, not a connection to the Colab GPU.

For real-model replay, open
`/frontend/?timeline=../data/processed/sample_final_emoji_timeline.json` and select
the emoji condition. That copy is produced from the original PCM and canonical
transcript by `scripts/enrich_emotions.py`; the original is preserved.

`notebooks/full_pipeline_emoji_gpu.ipynb` packages the updated code, registry,
SVGs and real 45.06-second recording without uploads. Run All on Colab's Python
GPU kernel to see actual recognized text and selected Twemoji images inline.
Recorded input and virtual arrival timing do not verify microphone/network/
browser latency. Saved original `full_pipeline_t4.ipynb` outputs remain separate;
old G4 performance does not verify this new version. The builder refuses to
overwrite notebooks containing outputs.

```powershell
.venv/Scripts/python.exe scripts/import_emoji_structure.py --source C:/Users/mnjoo/Desktop/VOVI/emotion-survey/emotion-survey/results/final-emoji-structure-2026-10-15.json
.venv/Scripts/python.exe scripts/prepare_emoji_assets.py
.venv/Scripts/python.exe scripts/build_t4_notebook.py
```
