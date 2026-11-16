# Korean small-corpus VA adaptation plan

Historical dataset plan: the 500-TAR source was replaced by the fourth-year
dialogue corpus. See `dialogue-emotion-dataset.md` and the new structure report.
Do not reuse the 350/75/75 archive split for the new recordings, which have no
explicit speaker ID in their CSV.

Historical plan below. As of 2026-10-15 the user authorized sequential
seven-emotion soft-label head training; the current protocol and execution status
are in `fine tuning/README.md`. The first run uses frozen V/A features and five
annotator vote distributions. Encoder fine-tuning and emoji training have not
started. The historical small-corpus split below does not apply to this run.

## Verified local structure

Source: `C:/Users/mnjoo/Desktop/VOVI/emotion-dataset/small/small`.
Read-only inventory of all 500 TAR archives found 80,000 WAV members, exactly
160 per archive, with identical six-digit indices 000001–000160. Example:

```text
emotion-dataset/small/small/F2001.tar
  F2001/wav_48000/F2001_000001.wav
  ...
  F2001/wav_48000/F2001_000160.wav
```

Archive total: 44,670,750,720 bytes (44.67 decimal GB). Archive IDs are proposed
speaker groups; verify against official speaker metadata. ID prefix counts are
F2=73, F3=66, F4=52, F5=53, F6=5, M2=62, M3=70, M4=59, M5=57, M6=3. Prefix sex/age
interpretation is not established without metadata. Previous user-supplied table
totaled 501 people; locally present archives number 500. Confirm official expected
inventory before declaring the entire distribution complete.

The TARs contain WAV only: no JSON/CSV/text labels, transcripts or measured VA.
Do not assign emotions from index ranges based merely on the 20+14×10 count
table. Obtain the official utterance-ID → text → emotion mapping, label codebook,
speaker metadata, expected file inventory and dataset use terms first.

Three WAV headers per archive were inspected (1,500 total): all sampled files
are mono PCM16; 1,422 have 44.1kHz headers and 78 have 48kHz headers despite the
`wav_48000` directory name. Sampled durations range 2.46–11.25 seconds. These are
header samples, not full duration bounds, corruption checks or listening quality
judgments. TAR inventories showed no read errors or naming duplicates. Full
decode, clipping/silence, duplicate-content and label checks remain pending.

Reproduce inventory without extracting 44GB or modifying the source:

```powershell
.venv/Scripts/python.exe scripts/inspect_small_emotion_dataset.py --root C:/Users/mnjoo/Desktop/VOVI/emotion-dataset
```

Detailed evidence: `data/validation/small_emotion_dataset_structure.json`.

## Research targets and legitimate supervision

Keep three targets separate:

1. Dataset emotion/style labels: the user's table describes 15 categories,
   including emotion and delivery styles. Exact names/order must be verified.
2. Continuous utterance VA: requires human VA ratings, not categorical labels
   silently replaced by coordinates.
3. Perceived suitability of the eight VoVi emoji: requires an explicit speech →
   emoji evaluation or accepted mapping policy, not merely emotion accuracy.

The confirmed survey JSON is byte-identical to the imported local registry:
crying, neutral, relieved, anxious_sweat, grinning_smiling_eyes, angry, open_mouth, heart_eyes, Twemoji 14.0.2. Its
participant-paired neutral-relative positions range [-2,2]. Classification
thresholds are null. The 40-session survey supplies emoji prototypes/uncertainty,
not utterance VA training targets. Do not train all Joy speech toward one emoji
centroid and claim the three positive roles have been learned.

Without genuine VA labels, use the corpus to evaluate class separation from
predicted VA and improve categorical recognition. That does not establish VA
regression accuracy. Do not report MAE/CCC against fabricated class centroids.
Kind is not automatically relieved; Hurry is not automatically heart_eyes;
Fear and Angry can share negative/high-arousal coordinates. Two-dimensional VA
need not distinguish every emotion/style category.

## Stage 0 — manifest and data quality

Create one row per source recording with archive/member, archive ID, utterance
index, verified speaker ID/demographics, transcript, official emotion, actual
sample rate/channels/frames/duration, waveform identity and split. Preserve
original files and all official labels. Record label-map and survey hashes.

Read directly from TAR or use checked extraction into a separate prepared-data
directory. Inspect every WAV header and decode; mark invalid/silent/clipped/long
records instead of silently dropping them. Resample using each actual rate to
mono 16kHz, matching the audEERING processor. Never relabel 44.1kHz samples as
48kHz. Keep normalization consistent across baseline and adapted experiments.
Pin model revision, library versions and preprocessing settings.

## Stage 1 — freeze evaluation groups before looking at scores

Primary proposed speaker split: 350 training, 75 development, 75 final-test
archive groups, after speaker identities and duplicate files are verified.
If all 160 recordings remain usable this gives 56,000 / 12,000 / 12,000 WAVs.
Stratify by verified demographics where sample counts allow; do not promise
all age/sex cells in every split with only a few older speakers.

Separate by actual person, not filenames or random WAV rows. Check cross-split
waveform duplicates and alternate recordings of the same source. Keep original
official split if supplied, audit its overlap, and report any extra custom split.
Freeze a seed and publish manifests before threshold tuning.

All archives share indices; this suggests repeated prompts but does not prove
identical text. Verify the official transcripts. Primary speaker-only evaluation
may share prompts and answers only the unseen-speaker question. Run a separate
experiment with disjoint speakers AND disjoint normalized prompt groups, with
label coverage checked. Its model must be trained without those prompts; it is
not a post-hoc subset score of a model trained on every prompt. Report reduced
coverage/counts and cells unsupported by the available prompt inventory.

No final-test data supplies neutral offsets, scalers, class centroids, thresholds,
early stopping, rating selection or hyperparameter decisions. Bootstrap final
uncertainty by speaker, not by independent WAV rows.

## Stage 2 — zero-shot baseline and output calibration

Use `audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim` unchanged to extract
arousal, dominance, valence (this is the published output order). Keep dominance
for diagnostics; initial VoVi mapping uses V/A. Raw values are regression outputs
approximately [0,1], not probabilities; out-of-range predictions are retained and
flagged. The model is English MSP-Podcast-trained and research/noncommercial.

Model source and loading reference:
https://huggingface.co/audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim

Cache raw outputs so boundary searches do not rerun the encoder. Aggregate
speaker-level class distributions and examine overlap/recording-condition effects.
Do not inherit the prior four-class model's softmax confidence/margin thresholds
as VA reliability estimates.

Compare these explicitly named baselines:

- B0: a frozen, predeclared survey-prototype mapping with an explicitly provisional
  scale conversion. `2*x-1` is only a range transformation, not validation of
  equivalence to survey ratings or a learned neutral reference.
- B1: frozen encoder/VA head with a low-capacity classifier on predicted V/A,
  fitted to genuine dataset labels on training only; tune regularization and
  decision rules on development. This tests label information in VA, not VA truth.
- B2: frozen encoder embeddings plus an auxiliary categorical head fitted to
  genuine labels. Compare B1/B2 to measure information lost by the 2D bottleneck.

For VoVi emoji calibration, estimate genuine neutral baseline from training
recordings (if official Neutral exists), tune axis gains/biases and distance
weights only when corresponding targets/evaluation policy exist. Survey centers
are initial reference geometry; their CI endpoints are not class boundaries.
Compare before/after mapping, preserve an unknown state in recognition metadata,
and separately implement the user-selected default-neutral/hold-previous UI.

## Stage 3 — supervised adaptation with categorical labels only

Start with B2's small auxiliary head, frozen audEERING encoder. Then unfreeze
only the last two of its 12 transformer layers if development results justify it.
Use original official 15-class labels as targets, with train-derived balancing
if actually imbalanced. Do not merge style labels into neutral by default.

The published VA head remains a reference branch; categorical improvement does
not prove its VA has improved. If the shared encoder changes, explicitly compare
VA drift against the frozen baseline. Teacher-output distillation can restrain
drift, but teacher agreement is not human VA accuracy. Choose this experiment
only to improve recognition, not as a substitute for true VA regression learning.

Proposed initial search, not established optimal settings:

- AdamW; head LR 1e-4, last-layer LR 1e-5; weight decay 0.01.
- FP16/BF16 only when supported; batch 4–8, gradient accumulation to effective 32,
  with dynamic padding/buckets and measured GPU memory.
- Freeze convolutional feature extractor initially; 5% warmup; maximum 10 epochs,
  patience 3 on development macro-F1. Repeat selected setup across three seeds.
- Preserve utterance emotion information. For long files, use explicit windows
  aggregated at recording level rather than arbitrarily retaining the first
  seconds or treating windows as independent test samples.
- Begin without pitch/time-stretch augmentation, which could alter the emotion
  target. Evaluate mild noise/gain augmentation separately against clean and
  actual microphone conditions; augment training only.

Do not fine-tune the text branch in this first audio experiment. Repeated scripts
can make text classification appear accurate by memorizing prompt labels. Later
audio/text fusion must include held-prompt and actual-STT-error evaluation.

## Stage 4 — genuine continuous VA fine-tuning (preferred for VoVi)

If no official continuous ratings exist, collect human V/A ratings for a pilot
subset (proposed 2,000–4,000 utterances, scope depends on annotation budget),
balanced across verified categories, speakers and observed output ranges. Select
within training/development; keep a separately rated, fixed final-test subset.
Have at least three independent raters per utterance, with documented scales,
anchors, instructions, agreement and handling of disagreement. Rate expressed
speech emotion, not the emotion word in a transcript. Ideally evaluate emoji
appropriateness separately with target DHH users.

Fit a low-capacity output calibrator against genuine VA first. Then fine-tune
the regression head, then last encoder layers only if required. Use MSE/Huber as
initial losses and optionally compare CCC loss when label variance/batches allow.
Early-stop on development VA metrics, never on test predictions. Do not force
survey emoji centroids as speech VA labels.

## Stage 5 — reporting and downstream UI threshold tuning

Always compare frozen baseline, calibration-only, head-only and partial-encoder
adaptation on the same frozen evaluation protocol. Report:

- Genuine categorical targets: macro-F1, balanced accuracy/UAR, overall accuracy,
  per-class precision/recall, confusion matrix and speaker-bootstrap intervals.
- Genuine continuous VA targets only: axis-wise MAE/RMSE/CCC and agreement limits.
- Emoji suitability only if independently labeled: eight-role confusion, coverage,
  abstention and positive-role errors; otherwise mark eight-role accuracy unavailable.
- Real-time behavior: processing RTF, p50/p95 latency, memory, invalid/suppressed
  inputs, temporal emoji switches and noisy-microphone degradation.

Tune spatial boundaries on development, then temporal hysteresis/minimum dwell
in timestamped streaming data. This isolated-utterance corpus alone does not
validate false switches or transition delay in conversations. Keep spatial
emotion mapping, reliability/abstention and temporal change thresholds separate.
Do not train temporal smoothing across unrelated clips concatenated as if they
were a genuine conversation. Do not promote any configuration into production
until its provenance, evaluation scope and measured limits are recorded.

## Immediate next steps

1. Obtain official labels/transcripts/codebook and resolve 500 vs documented 501.
2. Build a verified recording manifest and frozen speaker/prompt split policy.
3. Run frozen audEERING inference on a small balanced subset, then cache all outputs.
4. Compare calibration-only to frozen-embedding categorical-head baselines.
5. Decide on genuine VA annotation before calling an adaptation VA fine-tuning.

None of these training experiments has been run in this planning task.
