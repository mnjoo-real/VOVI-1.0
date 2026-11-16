# Current dataset: fourth-year dialogue emotion corpus

The new `emotion-dataset` replaces the previous 500-archive small-recording
corpus. Previous TAR inventory and fine-tuning plans are historical and must not
be applied to the new collection without revision. This document describes data
structure only; no model inference, training or evaluation accuracy is claimed.

```text
emotion-dataset/
  4차년도.csv              # CP949, 14,606 annotation rows
  4차년도/
    <wav_id>.wav           # 14,606 recordings
```

Join each CSV row to its WAV by the string `wav_id` → `<wav_id>.wav`. Keep IDs as
strings. The CSV is CP949, not UTF-8. Use a CSV reader that preserves quoted text
and embedded newlines. Never interpret recording IDs as speaker identifiers.

Counts alone do not establish a complete join: 16 CSV IDs have no matching WAV,
and 16 WAV IDs have no matching CSV row. There are 14,590 matched ID pairs.
The report preserves both lists. Do not pair these 16+16 items by position or
rename files to make counts match; resolve against the official distribution.

All 14,606 WAV headers were read successfully: 48kHz, mono, PCM16. Total header
duration is 84,792.62 seconds (23.55 hours), median 4.992 seconds, minimum 0.896
and maximum 44.117 seconds. Total audio file size is 8.14 decimal GB. These totals
include the 16 unreferenced WAVs and do not establish decoded/listening quality.

| CSV field | Content |
| --- | --- |
| `wav_id` | Recording identifier / WAV filename stem |
| `발화문` | Transcript |
| `상황` | Situation/context field; semantics require the dataset codebook |
| `1번 감정` … `5번 감정` | Five annotation slots' categorical labels |
| `1번 감정세기` … `5번 감정세기` | Respective intensity values, observed 0/1/2 |
| `나이` | Age metadata |
| `성별` | Gender metadata, observed male/female |

The actual fourth intensity header is `4번감정세기` (without the space after
`4번`). Preserve original header names or normalize deliberately. The five
annotation slots are retained, not overwritten by a single hard label. The CSV
does not establish a stable global identity for the person filling each slot.

Observed exact categorical labels:
`Happiness`, `Angry`, `Disgust`, `Fear`, `Neutral`, `Sadness`, `Surprise`.
Do not silently interchange Happiness/happy or Sadness/sad in downstream joins.
Intensity is not a supplied continuous Valence/Arousal target. In particular,
emotion strength is not equivalent to arousal and does not supply valence.
`상황` contains only five observed values: anger, sad, fear, disgust and neutral.
It is distinct from the seven evaluator labels and must not replace them as
ground truth or be fed as a target-derived feature during evaluation.
The meanings/anchors of 0/1/2 need an official codebook before training against
them. No continuous V/A, explicit speaker ID, session ID or split column exists.

## Annotation structure and agreement

All 14,606 rows have five labels, yielding 73,030 votes. No CSV duplicate recording
IDs or blank cells were found. Agreement counts refer to the largest count of
one label among five votes:

| Largest vote count | Recording count |
| --- | ---: |
| 5 | 6,382 |
| 4 | 3,848 |
| 3 | 3,319 |
| 2 | 1,053 |
| 1 | 4 |

Strict majority (at least 3/5) exists for 13,549 recordings; 1,057 have no majority.
Top votes are tied in 894 recordings; another 163 have a unique plurality of
only 2/5. Do not arbitrarily break ties or equate 2/5 plurality with majority.
Unanimous counts describe agreement, not model accuracy or label correctness.

| Strict-majority label | Recordings |
| --- | ---: |
| Sadness | 6,876 |
| Angry | 3,713 |
| Neutral | 1,150 |
| Disgust | 894 |
| Fear | 808 |
| Happiness | 63 |
| Surprise | 45 |

This distribution is highly imbalanced. Keep all five votes for potential soft
targets and agreement-stratified evaluation; majority is a baseline policy only.
The table includes every CSV row, including the 16 missing-audio entries. Among
14,590 actual audio-label pairs, 13,534 have a strict majority: Neutral 1,147,
Angry 3,711, Sadness 6,866, Disgust 894, Fear 808, Happiness 63 and Surprise 45.
The remaining 1,056 matched pairs have no majority.
Do not discard disagreement records without recording coverage and selection.
The CSV has 5,852 male and 8,754 female rows and 32 distinct age values. These are
recording-row counts, NOT unique people. Age/gender combinations do not identify
speakers. No speaker-independent split can yet be established from these columns.

Transcript duplication, situation values, path matching and WAV metadata are
recorded by the audit report. A full WAV-header scan is not a full decode, silence/
clipping analysis or listening review. Original CSV/audio remain unchanged.

## Reproduce and inspect evidence

```powershell
.venv/Scripts/python.exe scripts/inspect_dialogue_emotion_dataset.py --root C:/Users/mnjoo/Desktop/VOVI/emotion-dataset
```

The report is `data/validation/dialogue_emotion_dataset_structure.json`. Its scope
states which checks were actually performed. This new dataset has categorical
emotion and intensity supervision; genuine VA calibration and eight-role emoji
accuracy still require suitable targets and separately defined evaluation.
