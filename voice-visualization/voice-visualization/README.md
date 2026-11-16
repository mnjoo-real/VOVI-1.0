## Latest emoji structure (2026-10-15)

Current execution uses the genuinely trained seven-emotion soft-label head on a frozen
audEERING encoder (`provider: embedding_ser`). Provisional semantic mapping uses
😄/😢/😡/😐/😰/😮; Disgust is suppressed and 😌/😍 are not inferred. Actual general-listener
and DHH suitability evaluation is deferred to future work. See
[current provider and full recording replay](docs/final-emoji-pipeline.md).

Confirmed eight emojis in three arousal tiers: baseline crying / neutral / relieved; middle anxious_sweat / grinning_smiling_eyes; high angry / open_mouth / heart_eyes. See [current structure and pipeline](docs/final-emoji-pipeline.md) and [five-annotator label VA statistics](fine%20tuning/results/va-g4/label-statistics-2026-10-15/README.md). This supersedes earlier six-role descriptions. All coordinates retain observed neutral-relative survey values. The 3-2-3 grouping is qualitative, with no shared arousal values or snapping; thresholds remain unspecified.

# VoVi Caption Visualization Research Prototype

## 1. Project Overview

This repository implements an experimental caption visualization system for research on accessible meeting interfaces for Deaf and Hard-of-Hearing (DHH) users.

The immediate goal is to implement and compare the following two experimental conditions:

1. **Only STT (Baseline)**
2. **Ahn et al. Proposed Caption System**

Future versions will extend the same architecture with:

3. Emotion-integrated Ahn et al. — Emotion → Color
4. Emotion-integrated Ahn et al. — Emotion → Emoji

The current implementation should focus only on Conditions 1 and 2.

**Authorized extension:** `Ahn + Emotion → Emoji` is now implemented through a trained Korean SER + NLP fusion model. See [emotion implementation, model sources and usage](docs/emotion-emoji.md). Historical milestone non-goals below describe their original stages.

**Current experimental implementation: offline Milestone 6/6.5 plus a live microphone caption path.** Detailed Milestone 6.5 human review is deferred, not passed. Offline replay retains Milestone 5.8 word-level behavior and Milestone 6 data-only alignment units. The separate live path connects streaming ASR, syllable acoustics and Ahn visualization with explicit word fallback. Read [the live implementation and paper mapping](docs/ahn-live.md) for execution, causal statistics, performance evidence and limitations. The uploaded full paper under `papers/` is the primary implementation reference.

The initial system was designed as a **preprocessed replay prototype**. A live microphone prototype is now available at `/frontend/live.html` when served with `scripts/serve_live.py`.

A prerecorded audio file is analyzed in advance, converted into a canonical timeline representation, and then replayed with captions synchronized to the original audio timing.

This allows us to validate the visualization system independently from streaming ASR latency and real-time normalization problems.

---

# 2. Research Goal

Conventional speech-to-text captions primarily communicate the literal linguistic content of speech.

However, speech contains additional paralinguistic information such as:

- emphasis
- pauses
- extension
- speaking speed
- pitch variation
- volume variation

The caption visualization system proposed by Ahn et al. represents these characteristics visually.

The purpose of this project is to reproduce that visualization system and compare it against a plain STT baseline.

The primary independent variable should be:

> **Caption visualization condition**

The transcript itself should remain identical across conditions.

---

# 3. Experimental Conditions

## Condition 1 — Only STT

The baseline condition displays only the speech transcript.

### Characteristics

- Plain text caption
- White text
- Fixed font weight
- No pitch visualization
- No volume visualization
- No added speech-style punctuation
- No emotion information
- Pop-on caption presentation

### Pop-on behavior

When a caption segment begins, the entire segment should appear at once.

Example:

```text
그런데 정말 중요한 것은 인간관계입니다
```

No additional visual styling should represent acoustic or speech-style information.

---

## Condition 2 — Ahn et al. Proposed Caption System

This condition visualizes speech style using the design proposed by Ahn et al.

The system represents:

| Speech / Audio Information | Visualization |
|---|---|
| Extension | `~` |
| Emphasis | `!` |
| Pause | `…` |
| Speaking speed | Paint-on timing |
| Pitch | Text color |
| Volume | Font weight |

The implementation should keep these mappings modular so that future experiments can replace individual mappings without changing the feature detection system.

---

# 4. Ahn et al. Mapping Rules

## 4.1 Extension

Extension represents a deliberately elongated syllable.

Detection concept:

```text
syllable_duration > D_syllable
AND
syllable_volume > V_min
```

Mapping:

```text
syllable → syllable~
```

Example:

```text
정말~
```

The detection logic and visualization mapping must remain separate modules.

---

## 4.2 Emphasis

Emphasis is detected using both pitch and volume.

Detection concept:

```text
pitch > P
AND
volume > V
```

Mapping:

```text
word → word!
```

If several syllables inside the same word are detected as emphasized, only one exclamation mark should be displayed at the end of the word.

Correct:

```text
중요한!
```

Incorrect:

```text
중!요!한!
```

---

## 4.3 Pause

A meaningful inter-word pause is detected from the duration of silence between neighboring spoken units.

Detection concept:

```text
space_duration > D_space
```

Mapping:

```text
…
```

Example:

```text
그런데 … 중요한 것은
```

---

## 4.4 Speaking Speed — Paint-on Caption

The Ahn condition should use paint-on presentation.

Words should appear according to their actual word start timestamps.

Example timeline:

```text
1.20 s → 그런데
1.61 s → 그런데 정말
2.08 s → 그런데 정말 중요한
2.74 s → 그런데 정말 중요한 것은
```

The caption should therefore visually follow the speaker's speaking rate.

Do not artificially animate characters at a constant speed.

Use actual timing information.

---

## 4.5 Pitch → Color

Pitch should be normalized relative to the speaker/video pitch distribution.

The original design uses:

```text
Low pitch     → #83BF9A
Baseline      → #FFFFFF
High pitch    → #D35634
```

The median pitch acts as the neutral baseline.

Color should be continuously interpolated rather than mapped to only three discrete colors.

Conceptual mapping:

```text
minimum pitch
    ↓
#83BF9A
    ↓
#FFFFFF
    ↑
#D35634
    ↑
maximum pitch
```

The implementation must isolate this mapping in a dedicated function.

Example API:

```python
pitch_to_color(
    pitch,
    min_pitch,
    median_pitch,
    max_pitch
) -> str
```

The renderer should not calculate pitch normalization itself.

---

## 4.6 Volume → Font Weight

Volume should be visualized using four font-weight levels:

```text
300
500
700
900
```

The audio volume range should be normalized and divided into four levels.

Example:

```text
lowest volume  → 300
                → 500
                → 700
highest volume → 900
```

Example API:

```python
volume_to_font_weight(
    volume,
    min_volume,
    max_volume
) -> int
```

---

# 5. Important Experimental Constraint

## Use One Canonical Transcript

The STT engine must run once per source audio.

Do NOT independently run STT for each visualization condition.

Required pipeline:

```text
Audio
  │
  ▼
STT / Alignment
  │
  ▼
Canonical Transcript + Timing
  │
  ├───────────────► Only STT Renderer
  │
  └───────────────► Ahn Renderer
```

This ensures that transcription differences are not confounded with caption visualization differences.

Both conditions must display exactly the same linguistic content.

---

# 6. Development Strategy

Do not begin with live microphone streaming.

The first implementation should use:

```text
prerecorded audio
        ↓
offline preprocessing
        ↓
timeline.json
        ↓
audio replay
        ↓
synchronized caption renderer
```

After the offline/replay implementation is stable, the same architecture may later be adapted for live microphone input.

---

# 7. High-Level Architecture

```text
                         audio.wav
                             │
                             ▼
                  ┌─────────────────────┐
                  │      ASR / STT      │
                  │ transcript + timing │
                  └──────────┬──────────┘
                             │
                             ▼
                  ┌─────────────────────┐
                  │ Alignment / Units   │
                  │ word / syllable     │
                  └──────────┬──────────┘
                             │
                    ┌────────┴────────┐
                    │                 │
                    ▼                 ▼
             Transcript        Audio Features
                               - RMS / volume
                               - F0 / pitch
                               - duration
                    │                 │
                    └────────┬────────┘
                             ▼
                  ┌─────────────────────┐
                  │ Speech Style Engine │
                  │ extension           │
                  │ emphasis            │
                  │ pause               │
                  └──────────┬──────────┘
                             │
                             ▼
                  ┌─────────────────────┐
                  │   Canonical JSON    │
                  │    timeline.json    │
                  └──────────┬──────────┘
                             │
                  ┌──────────┴──────────┐
                  │                     │
                  ▼                     ▼
         Only STT Renderer        Ahn Renderer
         - plain text             - punctuation
         - pop-on                 - paint-on
         - white                  - pitch color
         - fixed weight           - volume weight
```

---

# 8. Technology Stack

## Backend

Use Python.

Backend responsibilities:

- audio loading
- STT
- word timing
- later: syllable alignment
- acoustic feature extraction
- speech-style detection
- normalization
- visualization parameter calculation
- timeline JSON generation

Suggested libraries may include:

- faster-whisper
- numpy
- scipy
- librosa or equivalent audio analysis tools
- aubio or an appropriate F0 extraction implementation

Do not tightly couple the project to one acoustic-analysis library.

Wrap pitch and volume extraction behind project-level functions.

---

## Frontend

Use a lightweight browser-based interface.

Initial implementation:

- HTML
- CSS
- vanilla JavaScript

Do not introduce React or another frontend framework unless complexity later requires it.

Frontend responsibilities:

- audio playback
- condition selection
- caption overlay
- pop-on rendering
- paint-on rendering
- per-unit text color
- per-unit font weight
- synchronization with audio `currentTime`

The frontend must not perform acoustic feature extraction.

---

# 9. Repository Structure

Use the following project structure:

```text
vovi-caption/
│
├── backend/
│   ├── __init__.py
│   ├── preprocess.py
│   ├── asr.py
│   ├── alignment.py
│   ├── audio_features.py
│   ├── speech_style.py
│   ├── ahn_mapping.py
│   └── schemas.py
│
├── frontend/
│   ├── index.html
│   ├── app.js
│   └── style.css
│
├── config/
│   └── ahn.yaml
│
├── data/
│   ├── audio/
│   ├── transcripts/
│   ├── processed/
│   └── samples/
│
├── scripts/
│   └── preprocess_sample.py
│
├── tests/
│   ├── test_audio_features.py
│   ├── test_speech_style.py
│   ├── test_ahn_mapping.py
│   └── test_timeline_schema.py
│
├── README.md
├── requirements.txt
└── .gitignore
```

Do not place unrelated responsibilities into one large script.

---

# 10. Module Responsibilities

## `backend/asr.py`

Responsible only for:

- transcription
- segment timing
- word timing

Expected output should be normalized into project-defined schemas.

The rest of the application should not depend directly on a library-specific Whisper response object.

---

## `backend/alignment.py`

Responsible for timing refinement.

Initial version:

```text
word-level timestamps
```

Future version:

```text
Korean syllable-level alignment
```

The entire system must work before syllable-level refinement is introduced.

---

## `backend/audio_features.py`

Responsible for extracting fundamental acoustic features.

Functions should conceptually include:

```python
extract_rms(...)
extract_pitch(...)
extract_duration(...)
```

The module should not decide whether something is an emphasis or extension.

It only returns acoustic measurements.

---

## `backend/speech_style.py`

Responsible for speech-style detection.

Conceptual API:

```python
detect_extension(...)
detect_emphasis(...)
detect_pause(...)
```

This module should return semantic speech-style labels.

It should NOT return CSS colors or font weights.

---

## `backend/ahn_mapping.py`

Responsible for mapping analyzed information to Ahn-style visual properties.

Conceptual APIs:

```python
pitch_to_color(...)
volume_to_font_weight(...)
map_extension(...)
map_emphasis(...)
map_pause(...)
```

Acoustic analysis must not occur here.

---

## `backend/schemas.py`

Defines the canonical internal data representation.

All backend modules and frontend exports should follow these structures.

Use Python dataclasses, TypedDict, Pydantic, or another explicit schema system.

Avoid unstructured nested dictionaries throughout the codebase.

---

## `backend/preprocess.py`

Orchestrates preprocessing.

Conceptual workflow:

```text
load audio
    ↓
ASR
    ↓
alignment
    ↓
audio feature extraction
    ↓
speech style detection
    ↓
Ahn mapping
    ↓
timeline.json
```

This should coordinate modules rather than reimplement their logic.

---

# 11. Canonical Timeline Format

The main artifact connecting backend analysis and frontend rendering is:

```text
timeline.json
```

The frontend should depend only on this timeline representation and the audio file.

Initial suggested structure:

```json
{
  "version": "0.1",
  "audio": {
    "src": "sample.wav",
    "duration": 12.84
  },
  "normalization": {
    "pitch": {
      "min": 105.2,
      "median": 174.8,
      "max": 281.4
    },
    "volume": {
      "min": 0.012,
      "max": 0.218
    }
  },
  "segments": [
    {
      "id": "seg_0001",
      "start": 1.24,
      "end": 4.62,
      "text": "그런데 정말 중요한 것은",
      "words": [
        {
          "id": "word_0001",
          "text": "그런데",
          "start": 1.24,
          "end": 1.82,
          "pause_before": 0.0,
          "style": {
            "emphasis": false,
            "extension": false,
            "pause_before": false
          },
          "visual": {
            "color": "#FFFFFF",
            "font_weight": 500
          },
          "units": []
        }
      ]
    }
  ]
}
```

---

# 12. Word-Level vs. Syllable-Level Units

Ahn et al. performs fine-grained visualization using syllable-level information.

However, the development sequence should be:

```text
1. working word-level system
2. verify complete visualization pipeline
3. introduce syllable-level alignment
4. refine detection accuracy
```

Do not block the initial renderer implementation on perfect Korean syllable alignment.

The schema should therefore support optional finer-grained units:

```json
{
  "text": "중요한",
  "units": [
    {
      "text": "중",
      "start": 2.10,
      "end": 2.25,
      "pitch": 180.0,
      "volume": 0.14
    },
    {
      "text": "요",
      "start": 2.25,
      "end": 2.42,
      "pitch": 195.0,
      "volume": 0.17
    },
    {
      "text": "한",
      "start": 2.42,
      "end": 2.58,
      "pitch": 171.0,
      "volume": 0.13
    }
  ]
}
```

This is a future acoustic/visual unit schema. Milestone 6 alignment units are data only and MUST NOT replace word-level rendering. Legacy manually authored visual units remain supported; `unit_type` alignment units are ignored by the production renderer until a separately authorized milestone.

---

# 13. Configuration

All empirical thresholds must be stored outside source code.

Use:

```text
config/ahn.yaml
```

Example:

```yaml
extension:
  duration_threshold: null
  min_volume_threshold: null

emphasis:
  pitch_threshold: null
  volume_threshold: null

pause:
  duration_threshold: null

pitch_mapping:
  low_color: "#83BF9A"
  neutral_color: "#FFFFFF"
  high_color: "#D35634"

volume_mapping:
  font_weights:
    - 300
    - 500
    - 700
    - 900

caption:
  font_family: "Noto Sans KR"
  font_size_px: 18
  text_color: "#FFFFFF"
  background_color: "#000000BF"
  max_lines: 2
```

Do not invent undocumented fixed threshold values and scatter them across the source code.

If a temporary development threshold is necessary, clearly label it as provisional and keep it in this config file.

---

# 14. Caption UI

The initial caption UI should approximate the Ahn et al. experimental caption presentation.

Default properties:

```text
Typeface: Noto Sans KR
Font size: 18px
Base text color: white
Caption background: #000000BF
Maximum lines: 2
Position: lower center
```

Development UI may include a condition selector:

```text
[ Only STT ] [ Ahn ]
```

This selector is for development only.

Research participants should not need to see internal condition names.

---

# 15. Renderer Architecture

Do not create two completely separate applications.

Use a shared playback system and condition-specific renderer logic.

Suggested architecture:

```javascript
renderFrame(currentTime, timeline, condition)
```

with:

```javascript
renderOnlySTT(...)
renderAhn(...)
```

or an equivalent strategy pattern.

---

# 16. Only STT Renderer

Responsibilities:

- identify current caption segment
- display full segment at segment start
- use plain text
- use fixed font weight
- use white text
- ignore all Ahn-specific visual metadata

Pseudo behavior:

```javascript
if (currentTime >= segment.start &&
    currentTime <= segment.end) {
    show(segment.text);
}
```

---

# 17. Ahn Renderer

Responsibilities:

- identify current caption segment
- reveal words according to word start timestamps
- use analyzed punctuation
- apply pitch-derived color
- apply volume-derived font weight
- later support syllable-level spans

Conceptual output:

```html
<span style="color:#f0f0f0; font-weight:500">그런데</span>
<span style="color:#df8f76; font-weight:700">정말!</span>
<span style="color:#ffffff; font-weight:500">중요한</span>
```

Each visual unit should be represented independently.

---

# 18. Playback Synchronization

The audio element is the master clock.

Do not use an independent animation timer that slowly drifts away from audio playback.

Use:

```javascript
audio.currentTime
```

to determine the visible caption state.

The renderer should be deterministic:

```text
same currentTime
+
same timeline.json
+
same condition
=
same visual state
```

This is important for reproducible experiments.

---

# 19. Seeking and Replay Behavior

The interface must correctly support:

- play
- pause
- resume
- seek forward
- seek backward
- restart

Paint-on captions must reconstruct the correct visible state after seeking.

Do not implement paint-on as a one-directional irreversible animation.

Example:

If the user seeks directly to `14.5 s`, the renderer should immediately display every word whose start time is ≤ `14.5 s` in the current segment.

---

# 20. Current Scope

## Implement now

- frontend shell
- audio playback
- canonical timeline format
- mock/sample timeline
- Only STT renderer
- Ahn renderer
- pop-on
- paint-on
- punctuation display
- pitch color display
- volume font-weight display
- condition switching
- synchronized playback

---

# 21. Explicit Non-Goals for the First Implementation

Do NOT implement the following yet:

- live microphone streaming
- real-time Whisper
- emotion recognition
- Emotion → Color
- Emotion → Emoji
- speaker diarization
- speaker direction detection
- haptic feedback
- smart-glasses hardware integration
- FER
- multi-speaker pitch normalization
- perfect Korean syllable alignment

These will be added only after the two-condition visualization pipeline works reliably.

---

# 22. Future Extension

The architecture must allow later conditions to reuse the same transcript and playback system.

Expected future structure:

```text
Canonical Timeline
       │
       ├── Only STT
       │
       ├── Ahn
       │
       ├── Ahn + Emotion Color
       │
       └── Ahn + Emotion Emoji
```

Emotion should be treated as an additional semantic information channel rather than hardcoded into the current Ahn renderer.

---

# 23. Testing Requirements

The initial project should include automated tests where practical.

At minimum test:

## Timeline schema

- valid sample timeline loads
- malformed timeline raises an understandable error

## Pitch mapping

- minimum pitch → low color
- median pitch → white
- maximum pitch → high color
- interpolation stays within valid color ranges

## Volume mapping

- minimum → 300
- increasing volume produces non-decreasing font weight
- maximum → 900

## Emphasis mapping

Multiple emphasized units in a single word should not produce:

```text
중!요!한!
```

Instead:

```text
중요한!
```

## Playback logic

Given a known current timestamp, the correct number of words should be visible in paint-on mode.

---

# 24. Coding Principles

1. Keep research logic explicit.
2. Prefer readable code over clever abstractions.
3. Separate detection from visualization.
4. Avoid hidden constants.
5. Store empirical parameters in configuration.
6. Preserve raw analysis values in processed data.
7. Make the renderer deterministic.
8. Make future experimental conditions easy to add.
9. Do not silently alter the transcript.
10. Do not introduce unnecessary framework complexity.

---

# 25. Reproducibility

Processed outputs should retain enough information to reconstruct why each caption unit appears as it does.

For example, do not store only:

```json
{
  "color": "#D35634"
}
```

Prefer storing both:

```json
{
  "pitch": 244.8,
  "pitch_normalized": 0.82,
  "color": "#D35634"
}
```

Similarly, preserve:

- raw volume
- normalized volume
- duration
- speech-style flags
- generated visual properties

This will make later debugging and research analysis easier.

---

# 26. Development Milestones

## Milestone 1 — Visualization Prototype

Input:

```text
manually prepared timeline.json
```

Output:

- playable audio
- Only STT visualization
- Ahn visualization

No machine learning required.

---

## Milestone 2 — STT Integration

Input:

```text
audio.wav
```

Output:

```text
transcript + word timing
```

Use one canonical transcript for all conditions.

---

## Milestone 3 — Acoustic Feature Extraction

Calculate:

- pitch
- volume
- duration
- inter-word silence

Store results in timeline data.

---

## Milestone 4 — Speech Style Detection

Implement:

- extension detection
- emphasis detection
- pause detection

Thresholds remain configurable.

---

## Milestone 5 — Automatic Ahn Mapping

Generate:

- punctuation
- paint-on timing
- pitch colors
- volume font weights

without manually editing timeline files.

---

## Milestone 6 — Syllable-Level Refinement

Introduce Korean syllable timing/alignment.

Validate whether syllable-level visualization improves fidelity.

---

## Milestone 7 — Live System

Only after the previous stages are stable:

```text
microphone
    ↓
streaming STT
    ↓
online feature normalization
    ↓
live speech-style visualization
```

---

# 27. Definition of Done for Current Phase

The first implementation is complete when:

1. The project can be launched locally.
2. A sample audio file can be played in the browser.
3. A sample `timeline.json` is loaded.
4. The user can switch between `Only STT` and `Ahn`.
5. Only STT displays plain pop-on captions.
6. Ahn displays paint-on captions.
7. Ahn supports `~`, `!`, and `…`.
8. Ahn text can display different pitch-derived colors.
9. Ahn text can display different volume-derived font weights.
10. Seeking to arbitrary audio positions reconstructs the correct caption state.
11. Both conditions use exactly the same transcript.
12. No STT or ML model is required yet for this first milestone.
13. The codebase is structured so backend preprocessing can be added without rewriting the frontend.

---

# 28. Research Reference

Primary implementation reference:

> Ahn et al., “Visualizing speech styles in captions for deaf and hard-of-hearing viewers,” International Journal of Human-Computer Studies, 2025.

This repository initially aims to reproduce the relevant caption visualization concepts rather than claim an exact reproduction of every undocumented empirical threshold used in the original study.

# 29. Milestone 1 Local Usage

From the repository root (the folder containing this README), run:

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
node --test tests/test_renderers.cjs
python -m http.server 8000 --bind 127.0.0.1
```

Open **http://127.0.0.1:8000/frontend/**. Python 3.10+ is required; Node 18+ is only needed for renderer tests. No third-party Python dependencies, build system, API server, or ML model is needed.

Use the audio controls to play, pause, resume, and seek. Switching conditions immediately reconstructs captions at the same media time. Restart sets time to zero and preserves play/pause state.

`data/audio/sample.wav` is an 18-second synthetic placeholder with quiet tones, not a recording of the Korean transcript. All timestamps and visual metadata are manually authored. Replace `audio.src` in `data/samples/sample_timeline.json` with a real recording path relative to that JSON, and update its duration and timestamps. No acoustic analysis is performed.

`config/ahn.yaml` records research defaults; detection thresholds remain unset. YAML is not dynamically loaded in this dependency-free milestone. Corresponding mapping defaults are named in Python, and caption defaults are CSS variables; change these together when designing a new experiment. Volume uses four equal-width bins and returns 500 for collapsed ranges. Collapsed pitch ranges return white; the median takes precedence over coincident endpoints.

Caption intervals are half-open `[start, end)`. Captions hide between segments and display at most two lines. Optional finer units use word reveal timing and inherit missing visual properties from their word. Unit emphasis produces one word-final exclamation mark. Syllable timing/alignment is deferred.

Noto Sans KR is requested through Google Fonts; an offline browser uses its sans-serif fallback. Long replacement captions may require segment splitting to fit the two-line overlay.

STT, feature extraction, style detection, emotion, diarization, microphone streaming, and preprocessing orchestration remain deferred to later milestones.

# 30. Milestone 2 — Word-Level STT Timing

Milestone 2 adds one offline faster-whisper transcription pass per audio file. The output is a shared canonical transcript with segment timestamps, word timestamps, and raw inter-word gaps. Only STT remains pop-on; Ahn uses word-timed paint-on. Generated words are white, weight 500, with all speech-style flags false. The Milestone 1 manual sample remains available for visualization comparisons.

## Setup and preprocessing

From the repository root, use Python 3.10+ and a virtual environment. These PowerShell commands use the environment's interpreter directly, so activation is optional:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Place a short, real Korean speech recording at **`data/audio/korean_sample.wav`**. The existing `sample.wav` contains synthetic tones, not Korean speech; it cannot validate real transcription. Use a browser-playable WAV, MP3, or another supported media file. No microphone input is implemented.

```powershell
.\.venv\Scripts\python.exe scripts/preprocess_audio.py --input data/audio/korean_sample.wav --output data/processed/sample_timeline.json
```

This creates UTF-8 JSON at `data/processed/sample_timeline.json`. Audio is referenced using a URL-encoded path relative to the output JSON. Keep the input recording and JSON under the served repository on the same drive; audio is not copied. Existing output JSON is replaced only after conversion and schema validation succeed.

`config/stt.yaml` configures the model, language, device, compute type, beam size, required word timestamps, and numerical timing tolerance. The defaults are multilingual `small`, Korean `ko`, CPU, and `int8`. CPU/int8 avoids a CUDA requirement; no automatic GPU fallback is claimed. `--device auto` and `--compute-type auto` can be explicitly passed to the engine, which decides compatibility. For a compatible CUDA installation, use `--device cuda --compute-type float16`. A smaller model can be selected with `--model tiny`. A local converted model directory can also be passed as `--model`; `--language auto` enables language detection. `--config` selects a different YAML file.

The first run downloads the selected model unless a cached/local model is supplied. Installation and model downloads need network access. The CLI loads the model once, calls transcription once, and consumes the lazy result iterator once. It does not separately transcribe each visualization condition. The [faster-whisper documentation](https://github.com/SYSTRAN/faster-whisper) describes model downloads, word timestamps, supported compute types, and CUDA dependencies.

## Replay generated captions

```powershell
.\.venv\Scripts\python.exe -m http.server 8000 --bind 127.0.0.1
```

Open **http://127.0.0.1:8000/frontend/?timeline=../data/processed/sample_timeline.json**. The `timeline` query parameter is resolved relative to the frontend page. The JSON's `audio.src` is resolved relative to that JSON, so the corresponding recording loads automatically. Opening `/frontend/` without the parameter still loads the original Milestone 1 mock timeline.

Use the audio controls to play, pause, resume, and seek. Switch conditions while playing; the media source and playback time stay unchanged. Restart returns to zero. Both renderers derive state from `audio.currentTime`.

## Schema additions and error handling

Existing version `0.1` timelines remain compatible. Generated timelines use `normalization: {"pitch": null, "volume": null}` because these features have not been analyzed. No fabricated acoustic measurements or normalized values are stored. `metadata` records the source filename, engine/version, model, language/probability, decoding settings, UTC preprocessing timestamp, schema version, duration source, and warnings. Absolute source paths are not included.

The ASR adapter returns project dataclasses, never faster-whisper objects. It retains ASR text and punctuation, trimming only leading/trailing segment whitespace. Each generated word's optional `separator` preserves the exact whitespace between ASR tokens, including no space before punctuation or within Korean text. Legacy words without this field retain the Milestone 1 single-space behavior. Schema validation checks that separators plus words reconstruct the canonical segment transcript. No spelling correction or speech-style punctuation is added; an ordinary ASR `!` or `…` remains transcript punctuation.

The numeric `word.pause_before` is a raw gap, distinct from the boolean `word.style.pause_before`. The first word has gap zero. Subsequent gaps use word start minus the previous word end. Floating-point overlaps within the configured `0.000001`-second tolerance are clamped to zero, with timestamps adjusted only enough to satisfy nonoverlap. This is numerical cleanup, not semantic pause detection.

If words lack timestamps, have impossible timing or substantial overlaps, or fail to reconstruct segment text, a warning is logged and stored. The segment is retained as one neutral entry marked `timing_source: "segment_fallback"`, covering the original segment interval. **That segment uses pop-on in both conditions; it has no valid word-level paint-on timing.** This deliberately avoids fabricated per-word alignment or dropping linguistic content. Review metadata warnings before using a timeline in research. Invalid segment intervals or intervals outside the full audio duration fail with an actionable error instead of creating impossible data. No speech produces an explicitly warned, valid empty timeline.

Audio duration comes from faster-whisper's full decoded media duration, not the final word timestamp; VAD is disabled. Whisper timestamps remain model estimates, not forced alignment. Long transcripts still need suitable segmentation to fit the two-line caption overlay. Some codecs that faster-whisper decodes may not play in every browser; use a browser-compatible recording. Noto Sans KR still requires font network access or uses a sans-serif fallback.

## Automated and manual verification

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
node --test tests/test_renderers.cjs tests/test_generated_timeline.cjs
```

Node 18+ is required only for frontend tests. The normal suite uses fake engine output and mocks; it downloads no model and needs no GPU. The generated-timeline frontend tests run the actual Python conversion in memory and check neutral paint-on, transcript consistency, query-path loading, matching audio URL, switching, and seek reconstruction. The `PYTHON` environment variable can select a different interpreter for those tests; otherwise they invoke `python`.

For a real integration check, run the preprocessing command above using a short Korean recording, then validate its output:

```powershell
.\.venv\Scripts\python.exe -c "from backend.schemas import Timeline; t = Timeline.load('data/processed/sample_timeline.json'); print(t.metadata); print([(s.text, s.start, s.end, [(w.text, w.start, w.end, w.timing_source) for w in s.words]) for s in t.segments])"
```

Confirm Korean transcription, finite segment/word timestamps, neutral styling, and no unexpected fallback warnings. Launch the generated timeline URL, listen to the matching audio, and verify full-segment pop-on versus word-timed paint-on. Seek forward and backward into sentences, pause/resume/restart, and switch conditions during playback. At the end of each segment, linguistic text must match across conditions, including ASR punctuation.

The initial Milestone 2 implementation contained no real Korean speech recording, so its first verification used mocked ASR output. The synthetic sample cannot validate real transcription; use your own Korean recording for the integration check above.

If the generated-timeline page returns 404 for `/data/processed/sample_timeline.json`, run preprocessing first; adding the WAV alone does not generate JSON. Leave the HTTP server running and refresh the page after the CLI reports `[Timeline] Saved`. Dependency installation pins PyAV 16.0.1 because faster-whisper 1.2.1 uses the `metadata_errors` argument supported by that version. If an older environment reports `open() got an unexpected keyword argument 'metadata_errors'`, rerun the requirements installation command.

An optional real-model integration test is skipped unless explicitly enabled. It uses `config/stt.yaml`, may download the selected model, and requires your real recording. It writes its output temporarily and checks Korean text, schema validation, and usable word timing:

```powershell
$env:VOVI_STT_INTEGRATION_AUDIO = "data/audio/korean_sample.wav"
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_stt_integration.py -v
Remove-Item Env:VOVI_STT_INTEGRATION_AUDIO
```

Current milestone supports **word-level STT timing only**. Pitch/volume extraction and normalization, extension/emphasis/pause detection, Ahn punctuation generation, syllable alignment, emotion, speaker diarization, and live microphone/streaming input remain intentionally unimplemented. Milestone 3 has not begun.

# 31. Milestone 3 — Raw Acoustic Measurements

The current pipeline is audio → one STT pass → canonical word timestamps → RMS + F0 + duration + raw gap → enriched canonical JSON. Milestone 3 measures acoustic features at word level. It does not detect emphasis, extension, or meaningful pauses; generate speech-style punctuation; map pitch to color; or map RMS to font weight. Generated style flags stay false and visuals stay white/500. The original research specification and earlier milestone examples above describe their respective stages; this section describes the current preprocessing behavior.

## Install, preprocess, and replay

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/preprocess_audio.py --input data/audio/korean_sample.wav --output data/processed/sample_timeline.json
.\.venv\Scripts\python.exe -m http.server 8000 --bind 127.0.0.1
```

Open **http://127.0.0.1:8000/frontend/?timeline=../data/processed/sample_timeline.json**. The existing command now includes acoustic analysis automatically. `--skip-audio-features` retains timing-only Milestone 2 output. `--audio-feature-config config/audio_features.yaml` selects analysis settings. Neither option changes the transcript or condition-specific behavior.

New direct dependencies are `numpy>=2.0,<3` (already present through STT) and `librosa==0.11.0`, whose audio-analysis dependencies are installed by pip. STT, YAML, and the compatible PyAV pin remain unchanged. Aubio 0.4.9 was attempted on Windows/Python 3.13, but its source build failed because Microsoft C++ Build Tools were unavailable. The actual backend is **librosa pYIN**, not aubio, and this implementation does not claim exact reproduction of the paper's aubio estimator. The [pYIN API](https://librosa.org/doc/0.11.0/generated/librosa.pyin.html) provides F0 candidates, decoded voicing flags, and voicing probabilities. The project wraps it in `backend/audio_features.py` so a later backend replacement does not affect the timeline or renderers.

## Definitions and parameters

`load_audio` decodes the recording once for feature analysis using PyAV, converts channels to floating-point samples, resamples to 16,000 Hz, and takes the arithmetic mean of all channels. Whisper still performs its own separate decode during its single STT pass; feature analysis does not decode again for each word. Only the first audio stream is used. The original sample rate and channel count, analysis sample rate, decoded duration, decoder/version, and pitch library/version are saved in `metadata.audio_features`.

The API analyzes any `(start, end)` interval, so future aligned syllables can reuse it. `slice_audio` uses `round(seconds * sample_rate)`, then clamps both indices to `[0, sample_count]`. A partly out-of-bounds interval uses the available samples and logs a word-ID warning. Empty, zero-length, reversed, nonfinite, or fully out-of-bounds intervals yield null acoustic measurements and an explicit status. Canonical schema validation still rejects impossible `end < start` timing; the measurement API handles malformed intervals safely without inventing valid timestamps.

RMS is `sqrt(mean(x ** 2))` over the actual interval samples, computed in float64. A silent valid interval has RMS zero, not null. Integer waveforms passed directly to the measurement API are rejected; decoding performs integer-to-float conversion. RMS is a raw amplitude measurement, not calibrated loudness, normalized volume, or a style decision. Downmixing can cancel opposite-phase channels, and resampling may change energy slightly.

Pitch defaults in `config/audio_features.yaml` are: pYIN, 65–600 Hz, 1,024-sample frames (64 ms), 160-sample hops (10 ms), no centering or padding, and minimum voiced probability 0.5. These are configurable implementation parameters, not paper-derived empirical speech-style thresholds. All other pYIN parameters are also explicitly configured and recorded: 100 thresholds, beta prior `[2, 18]`, Boltzmann parameter 2, resolution 0.1 semitones, max transition rate 35.92 octaves/second, switch probability 0.01, and no-trough probability 0.01.

The interval F0 is the **median of reliable voiced frames**. Reliability requires the estimator's voiced flag, finite F0 within the configured bounds, sufficient voiced probability, and frame RMS above the configured silence floor (default exactly zero). Quiet nonzero signals are not rejected merely for low RMS. Unvoiced/invalid frames never contribute zero Hz to pitch statistics. Out-of-range estimates are excluded, not clamped. If no valid voiced frame exists, `f0_hz` is null. `voiced_fraction` is reliable voiced frames divided by complete analyzed frames; frame counts are stored. For intervals shorter than one full frame, RMS remains available, F0 is null, frame counts/fraction are zero, and `status` is `too_short`. There is no padding to fabricate pitch in short words.

`word.duration` is explicitly stored and validated to equal `end - start`; timestamps remain authoritative. The existing numeric `word.pause_before` stays the sole raw gap field (first word in each segment is zero; later words use the previous word's end). There is no duplicate `timing.gap_before` field and no change to cross-segment gap semantics.

## Schema and statistics

Version `0.1` retains backward compatibility. Words and future units gain optional `acoustic` and `duration` fields. Acoustic values include `rms`, nullable `f0_hz`, `voiced_fraction`, `frame_count`, `voiced_frame_count`, and `status`. Durations supplied in JSON must agree with timestamps. Old timelines without acoustic data still load, and neither frontend renderer reads these measurements.

The existing `normalization` block now holds **descriptive statistics only**: `pitch` (Hz), `volume` (raw RMS), `duration` (seconds), and `gap` (seconds). Each contains min, median, max, and valid_count. No per-word normalized pitch/volume or visual mapping is calculated. Empty populations use null statistics and count zero; null/unvoiced or out-of-range F0 is excluded. Populations contain valid canonical word intervals with available RMS; silence is valid RMS zero. Segment-timing fallbacks are marked `segment_fallback`, are not treated as aligned words, and are excluded from word-level summaries. Duration and gap summaries use the same valid-word population, including first-word gap zeros.

Word-level failures or short intervals produce concise warnings stored in metadata; individual pitch failures retain RMS if possible. Missing dependencies or invalid global configuration fail the job with actionable CLI output. No values are manually adjusted to appear plausible. Frame bounds filter only estimator sanity; they cannot eliminate octave errors or prove that an accepted pitch is correct.

## Verification

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
node --test tests/test_renderers.cjs tests/test_generated_timeline.cjs
```

Ordinary tests download no Whisper model. Synthetic tests verify silence, low-amplitude signals, RMS, 220/440 Hz pitch with 3% tolerance, invalid/out-of-range pitch, slicing, clipping, short intervals, durations, summaries, schema validation, single feature-audio load, mocked-ASR preprocessing, and JSON round trips. Frontend regression tests verify that acoustic values do not change captions, switching, or seek reconstruction. The optional real-model test is still opt-in as documented above; it now runs the enriched pipeline.

Inspect real-word results and descriptive statistics with:

```powershell
.\.venv\Scripts\python.exe -c "from backend.schemas import Timeline; t = Timeline.load('data/processed/sample_timeline.json'); from dataclasses import asdict; print(asdict(t.normalization)); print([(w.text, w.start, w.end, w.duration, asdict(w.acoustic) if w.acoustic else None) for s in t.segments for w in s.words])"
```

Real Korean sample results are a plausibility check, not scientific validation or proof of pitch accuracy. Word boundaries are Whisper estimates; words can contain voiced and unvoiced sounds. No forced alignment, speaker-specific normalization, emotion recognition, live microphone input, or Milestone 4 detection logic is implemented.

During verification, a fresh Whisper pass changed one spelling and several boundaries by 20–60 ms compared with the accepted Milestone 2 sample. This is ASR rerun variability, not feature enrichment. The shipped enriched sample retains the previously accepted canonical transcript/timestamps/gaps and measures those original intervals via `enrich_timeline`; its original STT timestamp remains intact and `metadata.audio_features.analyzed_at` records the measurement time. The normal CLI still performs one new STT pass per job, while the enrichment API never invokes Whisper or changes canonical text/timing/style/visual properties. Summary statistics weight each valid word equally, without duration/frame weighting. Sparse voiced support, such as a high F0 supported by only two frames, must be reviewed; these estimates are retained transparently rather than manually corrected.

# 32. Milestone 4 — Provisional Detection and Development Clip (historical stage)

`data/audio/speech_full.wav` is the authoritative single-speaker recording for STT, canonical timing, acoustic measurements, recording distributions, threshold resolution, detection, and diagnostic statistics. `speech_debug.wav` is a development excerpt only: it is not an experimental stimulus and never supplies primary thresholds. Generating a different debug clip cannot alter full analysis.

The original Ahn et al. method operates at syllable level. This implementation has word timestamps and uses a **temporary word-level proxy**, not an exact replication. The paper does not provide a single universal fixed threshold set sufficient for exact reproduction; current percentile defaults are **PROVISIONAL DEVELOPMENT DEFAULTS**, not paper-reported constants, and require later validation/tuning.

## Commands

From the repository root, run the authoritative analysis first. The existing STT/audio feature settings remain in effect; one ASR pass and one feature-analysis decode are used per job:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/preprocess_audio.py --input data/audio/speech_full.wav --output data/processed/speech_full_timeline.json
.\.venv\Scripts\python.exe scripts/make_debug_clip.py --timeline data/processed/speech_full_timeline.json --audio data/audio/speech_full.wav --output-audio data/audio/speech_debug.wav --output-timeline data/processed/speech_debug_timeline.json --duration 45
```

The full-source filename automatically enables detection using `config/speech_style.yaml`. Other existing audio inputs retain Milestone 3 behavior. `--speech-style-config` can explicitly select a config declaring its authoritative source filename; mismatched sources are rejected. `--skip-speech-style` produces measurement-only output. For timing-only full-source output, pass both `--skip-speech-style` and `--skip-audio-features`. Independent preprocessing of `speech_debug.wav` is rejected: derive its analysis from the full timeline instead.

Generated artifacts are `speech_full_timeline.json`, `speech_full_detection_report.json`, `speech_full_detected_events.json`, `speech_debug_timeline.json`, `speech_debug_metadata.json`, and `data/audio/speech_debug.wav`. The debug generator never invokes Whisper, extracts acoustic features, or resolves thresholds again.

## Pure detection rules and eligibility

`backend/speech_style.py` consumes measured features only; it does not load audio, run ASR, measure RMS/F0, insert transcript punctuation, or calculate colors/font weights. Pure scalar detectors can later consume aligned syllable measurements without coupling to an ASR or pitch library.

The extension proxy is `duration_per_syllable = (word.end - word.start) / Korean_syllable_count`. Counting uses NFC Hangul syllable blocks and ignores punctuation. NFC is applied only for counting, never to the transcript. Pure Hangul words with ordinary punctuation are eligible. English-only, numeric, empty, invalid-duration, and mixed alphanumeric pronunciation (such as `AI기술`) have unavailable extension proxies: the stored count remains inspectable, but duration-per-syllable is null and `extension_available` is false. This conservative fallback avoids guessing English/number pronunciation.

All comparisons are strictly greater than thresholds, and labels are independent:

- Extension: duration-per-syllable > duration threshold **and** RMS > minimum RMS threshold. F0 is not required.
- Emphasis: voiced F0 > pitch threshold **and** RMS > emphasis RMS threshold. Missing/unvoiced F0 cannot become emphasis.
- Pause-before: raw gap > gap threshold. Missing gaps cannot become pauses.

The canonical `word.pause_before` remains the raw numeric gap; `word.style.pause_before` is semantic. Existing explicit zero gaps stay zero. Missing/null gaps now remain null rather than being silently replaced by zero. First-word gaps generated by ASR conversion are still explicitly zero per segment, and cross-segment semantics are unchanged.

Aligned positive-duration words with available, finite nonnegative RMS provide the analysis cohort. Invalid intervals and segment-level timing fallbacks are excluded. Pitch distributions include reliable voiced F0 within the recorded analysis bounds. Duration distributions include only available proxies. Pause thresholds use strictly positive valid within-segment gaps; zeros and missing values do not dilute the positive-gap distribution. RMS includes valid measured intervals, including legitimate zero RMS; the strict minimum-RMS extension rule prevents zero-energy intervals from being flagged.

`config/speech_style.yaml` supports `quantile` (linear interpolation) and `fixed` strategies. Defaults are 0.95 for extension duration-per-syllable, 0.10 for minimum extension RMS, and 0.90 for emphasis pitch, emphasis RMS, and positive pause gaps. These are conservative engineering choices; they were not tuned to make the selected clip look good. Empty eligible populations resolve to null, disable the related rule, and produce warnings. Counts alone do not prove correctness.

Metadata under `metadata.speech_style_analysis` records the authoritative source, full-recording scope/duration, exact resolved numerical thresholds, strategies, interpolation method, cohort sizes, quantiles, counts, percentages, approximation, and analysis timestamp. The detection report repeats this compact diagnostic structure. Event lists retain original word text and timestamps alongside labels, derived values, and raw measurements. No detector modifies RMS, F0, voiced fraction, timestamps, duration, raw gaps, or neutral visuals.

## Automatic debug selection and audio preservation

`config/debug_clip.yaml` defaults to a 45-second target with CLI overrides in the 30–60-second development range. Candidate starts use a five-second grid. If possible, candidates exclude the first/last 30 seconds. Short recordings relax avoidance and may use the whole recording; no manual timestamp is hardcoded.

The deterministic development score uses these weights: speech coverage 0.30, word count 0.10, valid-F0 ratio 0.15, RMS IQR variation 0.10, F0 IQR variation 0.10, word-duration IQR variation 0.10, raw-gap IQR variation 0.05, and representativeness 0.10. Coverage/F0 ratios remain ratios; counts and variation are min-max scaled across viable candidates. Representativeness penalizes RMS/F0 medians far from full-recording medians using full-recording IQR scales. The score does not maximize RMS or use emotion recognition. Ties choose the earliest start. Weights, raw components, normalized components, candidate count, and selected score are recorded. This is a development heuristic, not a scientific contribution or stimulus-selection method.

Approximate boundaries snap within 2.5 seconds to canonical word starts/ends. Candidates cutting any canonical word are rejected. If no safe candidate exists, the generator fails clearly rather than fabricating alignment. The selected interval is rounded to native audio sample boundaries. Debug captions contain complete words only; partial segment text is reconstructed from those unchanged word tokens, timestamps are rebased, and any partial words omitted by the public subsetting API are explicitly listed. Raw acoustics, derived values, style flags, and gap values are copied from full analysis. Full thresholds and full recording statistics are copied verbatim and marked as full-recording scope. A first debug word's raw gap/style may describe context preceding the clip; that context is documented instead of silently recalculated.

The provided `speech_full.wav` has MP3 contents despite its extension. It is preserved untouched. The debug utility decodes the source and writes a valid IEEE float32 WAV at the original sample rate and channel count (44.1 kHz stereo for this source). It does not downmix the saved artifact, normalize loudness, compress dynamics, denoise, pitch-shift, time-stretch, or apply EQ. The measurement pipeline's 16 kHz mono waveform is separate from this saved excerpt. Existing PyAV handles decoding; SoundFile, already installed through librosa and now declared as a direct dependency, handles WAV writing. Native-rate decoded samples are preserved without PCM16 requantization; codec decoding/float representation is the mandatory container conversion, not an acoustic effect.

Debug metadata records source/output filenames, source interval, actual duration, encoding/rate/channels, selection criteria/settings/score, generation timestamp, threshold provenance, and omitted partial words. The debug timeline also records the originating full timeline filename and SHA-256. No machine-specific absolute paths are stored, and the full timeline is never overwritten by debug generation.

## Frontend inspection and tests

```powershell
.\.venv\Scripts\python.exe scripts/inspect_styles.py --timeline data/processed/speech_debug_timeline.json
.\.venv\Scripts\python.exe -m http.server 8000 --bind 127.0.0.1
```

Open **http://127.0.0.1:8000/frontend/?timeline=../data/processed/speech_debug_timeline.json**. Listen while consulting the printed candidate events at rebased clip times, and inspect the JSON for proxy duration, RMS, F0, and voiced fraction. Assess elongation, emphasis, and pauses by listening; no perceptual correctness is claimed automatically. Counts, distributions, and the full event list support later tuning.

Automatic Milestone 4 outputs set `metadata.visual_mapping_enabled = false`. The existing Ahn renderer respects this gate: paint-on timing remains active, but semantic labels do not generate `~`, `!`, or `…`, and text stays white/500. Ordinary ASR punctuation is retained as linguistic text. Legacy manual Milestone 1 timelines without the gate keep their working visualization behavior. Do not enable automatic mapping as part of this milestone.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
node --test tests/test_renderers.cjs tests/test_generated_timeline.cjs
```

Tests cover Hangul counts and mixed/empty text, all strict conjunctions and boundaries, missing values, quantile validation/determinism, empty distributions, simultaneous labels, raw-data preservation, authority checks, full/debug threshold identity without recalibration, selection determinism, word-safe boundaries, rebasing, short recordings, exact stereo sample preservation, schema round trips, and the visualization gate. Ordinary tests use fixtures and never download a Whisper model.

Word-average syllable duration cannot localize an elongated syllable, and F0/RMS medians can hide brief peaks. Mixed pronunciation remains unavailable; ASR boundary/word errors, unvoiced content, sparse voiced support, music/applause, and estimator octave errors can affect candidates. Quantiles are relative to this full recording, not universally validated perceptual thresholds. No syllable forced alignment, speaker-specific normalization, emotion recognition, streaming, or Milestone 5 punctuation/color/font-weight mapping is implemented.


# 33. Milestone 5 — Two Completed Visualization Conditions

The first two experimental visualization conditions are implemented using **the same audio, canonical linguistic transcript, ASR result, and segment boundaries**. Only STT is plain white, weight 500, full-segment pop-on. Ahn uses real word-start paint-on, extension `~`, emphasis `!`, pause-before `…`, continuous pitch color, and four RMS font weights. Condition changes redraw at the same media time without restarting audio. Media `currentTime` remains authoritative for play, pause, resume, seeking, and restart.

This is an **Ahn-style word-level implementation / provisional reproduction prototype**, not an exact reproduction. The original work uses finer syllable-level information. Current detection uses the unchanged Milestone 4 provisional thresholds and word-duration proxy. Korean syllable forced alignment, syllable acoustic measurements/detection, and fidelity validation are deferred to Milestone 6. Emotion, diarization, live microphones, streaming, online thresholds, and other future conditions are not implemented.

## Enrich existing analysis without repeating STT

From the repository root:

```powershell
.\.venv\Scripts\python.exe scripts/map_timeline.py --timeline data/processed/speech_full_timeline.json --debug-timeline data/processed/speech_debug_timeline.json
.\.venv\Scripts\python.exe scripts/serve.py --port 8000 --bind 127.0.0.1
```

Open **http://127.0.0.1:8000/frontend/?timeline=../data/processed/speech_debug_timeline.json&debug=1** for quick inspection with the existing 45.060-second development WAV. Expand Developer word inspection to see the most recently revealed word's F0, RMS, duration, raw gap, semantic flags, and mapped appearance. Remove `&debug=1` to hide the entire debug panel; debug information does not enter the caption. The condition selector and audio controls use the production renderer. The debug clip contains two extension cues but no detected emphasis or pause cues; test those rare channels with the full timeline or deterministic tests, rather than changing detection thresholds or injecting events into this clip.

The corresponding full replay is **http://127.0.0.1:8000/frontend/?timeline=../data/processed/speech_full_timeline.json&debug=1**. Both conditions use whichever single source the selected timeline references. The debug file remains a development excerpt, not an experimental stimulus.

The mapping command enriches both JSON files in place and writes `speech_full_visualization_report.json` and `speech_debug_visualization_report.json`. It never invokes STT, acoustic extraction, detection, or debug selection. It preserves existing serialized transcript, timestamps, duration, gaps, raw features, derived values, semantic labels, and normalization exactly. Debug provenance retains the updated full-timeline SHA-256. Mismatched detection or normalization contexts are rejected.

For a new full recording analysis, the existing command now also maps visuals automatically after detection:

```powershell
.\.venv\Scripts\python.exe scripts/preprocess_audio.py --input data/audio/speech_full.wav --output data/processed/speech_full_timeline.json
.\.venv\Scripts\python.exe scripts/make_debug_clip.py --timeline data/processed/speech_full_timeline.json --audio data/audio/speech_full.wav --output-audio data/audio/speech_debug.wav --output-timeline data/processed/speech_debug_timeline.json --duration 45
```

This performs one ASR pass for both conditions. Newly derived debug timelines copy mapped visuals and full normalization. `--skip-visual-mapping` preserves Milestone 4 semantic-only output and its disabled rendering gate. `--skip-speech-style` preserves measurement-only behavior. Other existing input files retain their accepted Milestone 3 behavior unless an explicit full-source speech-style configuration is supplied. `--mapping-config` selects mapping configuration; the enrichment command accepts `--config`.

## Mapping rules and provenance

`backend/audio_features.py` measures; `backend/speech_style.py` detects; `backend/ahn_mapping.py` maps already measured acoustics and already detected labels; the frontend renders mapped properties. The frontend does not recalculate pitch normalization, RMS bins, or automatic marker strings. Legacy manually authored Milestone 1 timelines without mapping metadata retain their established flag-based display.

`config/ahn.yaml` is the source of mapping colors, four font weights, marker strings, and suffix order. Pitch uses full-recording valid voiced F0 min/median/max with piecewise linear RGB interpolation: `#83BF9A` at minimum, `#FFFFFF` at median, `#D35634` at maximum. Channels round to nearest integer with ties to even. Values outside valid bounds clamp to endpoints. Null/unvoiced F0 remains white; no zero-pitch placeholder is introduced. Missing normalization or a fully collapsed range is neutral. If one interpolation side collapses, its median endpoint is white while the other valid side remains usable. The legacy scalar API still accepts finite values below minimum for clamping; analyzed F0 must satisfy the acoustic schema's voiced availability and positive-Hz rules.

RMS uses four equal-width bins over full-recording valid RMS min/max: 300, 500, 700, 900. Exact internal boundaries enter the upper bin; extrema and out-of-range values clamp. Missing RMS/normalization or a collapsed range yields neutral 500. Pitch color and RMS weight remain independent of emphasis: emphasis does not force maximum red or boldness. Unvoiced words can still receive measured RMS weights. Segment timing fallbacks and invalid intervals retain neutral white/500.

For this supplied full recording, pitch min/median/max are **101.40847938173854 / 226.34692241356368 / 400.97481460606457 Hz**. RMS min/max are **0.0011635940481095175 / 0.12329573070605578**; bin boundaries are **0.031696628212596084 / 0.06222966237708265 / 0.09276269654156921**. These are existing full-analysis statistics, never recomputed from the debug subset.

Metadata `visual_mapping` records full source/scope, granularity, numeric ranges, valid populations, interpolation/bin rules, colors, weights, and punctuation conventions. `visual_mapping_enabled=true` activates mapped display; false still preserves Milestone 4 inspection behavior. Full and debug mapping contexts are identical. Diagnostic reports count all canonical entries, including neutral fallbacks, and record valid pitch, weights, cues, and simultaneous-cue words; they are development diagnostics, not research outcomes.

## Schema, DOM, and punctuation

Timeline version remains 0.1. The legacy `Visual` shape is unchanged. Its compatible `MappedVisual` extension adds nullable `extension_marker`, `emphasis_marker`, and `pause_before_marker`. Raw, semantic, and visual data remain separately inspectable. Existing explicit linguistic punctuation is never rewritten. The renderer creates independent text and marker spans using `textContent`, with classes `word-text`, `extension-marker`, `emphasis-marker`, and `pause-marker`. Pitch colors affect caption text only; RMS changes weight only. Caption size remains 18 px, Noto Sans KR, neutral white, background `#000000BF`, two-line lower-center layout, without added animation or decorative effects.

At current word granularity, extension and emphasis each generate at most one word cue. Combined suffix order is **word~!**, a configurable implementation convention, not an attributed paper rule. Pause markers precede their word boundary. Ordinary ASR punctuation remains inside the lexical text span, so combinations such as `word!` followed by a separate emphasis `!` can look awkward; this is retained transparently rather than corrupting the transcript. The actual full recording has a pause cue associated with `중결승,`, preserving its comma. Future `units[]` can have distinct mapped acoustic appearances and markers; emphasis is collapsed to one word-final cue. Units without measurements inherit the mapped word appearance. No syllable alignment or finer-unit measurements are fabricated.

## Validation

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
node --test tests/test_renderers.cjs tests/test_generated_timeline.cjs tests/test_mapped_renderers.cjs
```

Tests verify exact color endpoints and interpolation, null/degenerate mapping, weight monotonicity and bin boundaries, configurable combined markers, full/debug context equality, raw/transcript/semantic immutability, cached-file enrichment, future units, Only STT isolation, marker DOM separation, and deterministic paint-on plus media events. Existing Milestone 1–4 tests remain in the suite. Ordinary tests download no model. Manual listening is still required to assess whether detected cues match perceived speech style; successful rendering does not validate detector accuracy. Noto Sans KR depends on font availability; an offline browser may fall back to sans-serif. Long ASR segments can be clipped by the preserved two-line layout. The 43 segment timing fallbacks remain segment pop-on, and sparse voiced support plus the existing within-segment-only gaps remain limitations.


The current launch command uses `scripts/serve.py`, a small standard-library static server with HTTP byte-range support. Real Chrome validation found that the float32 debug WAV loaded through the basic `python -m http.server` but seeking reset to zero; range-enabled responses restored seeking. No API server or framework is introduced. If an older server already occupies port 8000, stop it before running the new command (or select another port and use that port in the URL). The server serves the repository root regardless of the invoking directory.

The shipped full visualization report contains 1,629 canonical entries, 721 valid pitches, weights 300/500/700/900 at counts 422/917/275/15, and 61/14/1 extension/emphasis/pause cues with zero multiple-cue words. Full/debug raw/transcript/semantic preservation and mapping identity were checked on all 91 debug entries. Headless Chrome loaded the real 45.06-second WAV and passed rendering, baseline isolation, play/pause/resume/restart, forward/backward seek, switching without playback restart, and hidden debug checks. `speech_debug_ahn_preview.png`, `speech_debug_stt_preview.png`, and `speech_debug_browser_validation.json` record that inspection. Screenshots were visually reviewed; no human listening validation or detector correctness is claimed.

Real Chrome checks also loaded the original full recording and verified separate emphasis and pause marker spans at 39.8 and 261.3 seconds respectively. The final suite contains 76 Python tests (75 passed, one opt-in model test skipped) and 16 passing frontend tests.


# 34. Milestone 5.5 - Detection and Visualization Validation

This section records the accepted pre-5.6 diagnostic snapshot. Current global-gap semantics and comparison tooling are in section 35; archived results retain the earlier segment-local measurements.

Milestone 5.5 adds diagnostic tooling only. The two experimental conditions, production measurement/detection/mapping code, thresholds, labels, transcript, normalization, and full/debug audio remain unchanged. No syllable alignment or Milestone 6 implementation is included. Diagnostic grouping cutoffs and deterministic sampling counts are isolated in `config/validation.yaml`; they are never used as production thresholds.

From the repository root:

```powershell
.\.venv\Scripts\python.exe scripts/analyze_validation.py --timeline data/processed/speech_full_timeline.json --audio data/audio/speech_full.wav --debug-timeline data/processed/speech_debug_timeline.json --output data/validation
.\.venv\Scripts\python.exe scripts/serve.py --port 8000 --bind 127.0.0.1
```

Open **http://127.0.0.1:8000/frontend/validation.html**. Select a category/event, listen to its native-rate/channel context WAV, inspect raw values and current decisions, choose a manual judgment, and save it locally. Export downloads `validation_annotations.json`; no database, save endpoint, or production-data writes are introduced. Unsaved events are not automatically judged. Browser storage is scoped to the dataset fingerprint; export before clearing it or changing browsers. The optional iframe preview reuses the unchanged production renderer and full canonical timeline at the event clip's source time. It does not play a second audio stream or create another experimental condition.

Suggested first-pass order: all emphasis events, representative extension events, pause/large gaps, F0 examples, RMS examples, then near-threshold negatives. See `data/validation/README.md` for a short 15-25 minute starting workflow. This is engineering/perceptual sanity validation, not a formal DHH study, an accuracy estimate, or evidence for automatic parameter tuning.

The tool reads the stored full analysis, classifies every canonical entry's recorded F0 status, reports availability by duration/RMS quartiles, and compares recorded voiced support. It labels low RMS/short duration as associations rather than invented causes. Diagnostic duration bins use exact serialized durations without rounding; binary floating-point values near decimal boundaries remain visible in raw metrics. Valid F0 requires positive finite pitch with voiced frames; recorded statuses identify invalid intervals, short intervals, fallbacks, and estimator exceptions. Unvoiced status means no frames passed the existing reliability filter; it does not prove the perceptual reason.

Production gaps remain within-segment only. Independently calculated chronological gaps are stored exclusively in `diagnostic_global_gaps.json`. Tiny negative differences within the configured tolerance are diagnostic zero; substantial overlaps retain their signed evidence and have unavailable silence gaps. Missing/invalid timestamps are excluded explicitly; remaining adjacency is among valid timed entries. No gap is inferred before the first entry. Reports distinguish all-entry counterfactual counts from counts passing the existing production eligibility filter, including the consequences of timing fallbacks.

RMS reports preserve equal-range production weights and exact full-source boundaries. Quartile-based counts are explicitly **DIAGNOSTIC COUNTERFACTUALS** over finite measured RMS, with missing entries unassigned. Distributional outliers are not assumed erroneous. Punctuation collisions use explicit criteria: terminal lexical punctuation adjacent to suffix cues, or linguistic punctuation at/near a pause marker. The transcript is never rewritten.

Outputs under `data/validation/` include the main JSON/Markdown report, summary, F0 per-entry coverage, diagnostic gaps, visual examples, six example packages, one master event package, and 128 event-centered WAV files. Sampling includes 30 F0 examples, 20 RMS examples, 20 extension positives, all 14 emphasis positives, 14 pause/gap review events, 20 near-threshold negatives, and 10 representative visual examples. Sample categories can reference the same canonical word; event IDs identify distinct review tasks. All global gaps above the existing pause threshold are also listed as diagnostic evidence, without generating clips for every unsampled boundary.

Listening WAVs use approximately 1.5 seconds of context around each word or pause interval, bounded by full duration and native sample indices. A single PyAV native-rate float-planar decode writes all excerpts through SoundFile as float32 WAV, preserving stereo 44.1 kHz for this source. No normalization, denoising, EQ, compression, pitch shifting, time stretching, or new feature extraction occurs. Full/source SHA-256 fingerprints and production-file hashes verify read-only behavior. Regenerating replaces generated diagnostics/clips only; browser-exported human annotations are not written or overwritten by the tool.

The original debug clip remains 45.06 seconds with two extension cues, no emphasis/pause cues, valid pitches below and above the full median, and all four weights. It is not replaced. A concatenated validation WAV was deemed unnecessary because the category-indexed clips already expose every channel while retaining source provenance.

Initial diagnostic findings: F0 is available for 721/1629 entries (44.26%) and unavailable for 908 (55.74%). Availability generally increases with duration and RMS but does not establish causal explanations. Among valid pitches, 337 have voiced fraction at or below 0.10; production requires at least one reliable frame, not a minimum word-level fraction. There are 470 segment boundaries, 132 positive boundary gaps, and 125 boundary gaps exceeding the unchanged pause threshold. Applying that same threshold globally yields 126 temporal candidates, or 89 after current eligibility filtering, compared with one current pause. The omission of cross-segment gaps may explain sparse pause labels; their perceptual meaningfulness requires listening.

Current RMS weight counts remain 422/917/275/15. Diagnostic quartile counts are 396/396/396/397 over 1585 measured entries (44 missing-RMS entries excluded). Ten RMS values exceed the diagnostic Tukey upper fence; this is not evidence of corrupted measurements. One punctuation-near-pause case is recorded, with lexical punctuation preserved. Recommendations are classified separately in the report and none are automatically implemented. No objective production software bug has been established by these diagnostics.

Run all regression and validation tests:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
node --test tests/test_renderers.cjs tests/test_generated_timeline.cjs tests/test_mapped_renderers.cjs tests/test_validation_page.cjs
```

Tests cover same/cross-segment chronological gaps, overlaps, missing timestamps, tiny floating-point differences, deterministic sampling, canonical references, clip bounds, exact native stereo samples, input immutability, annotation/export schema, and the validation-page workflow. Listening judgments remain human work; no perceptual correctness is claimed automatically.

Validation verification: the final Python suite discovers 86 tests (85 passed, one opt-in model test skipped); all 19 frontend tests pass. Real Chrome checks passed event playback, the unchanged renderer preview, explicit judgment saving, cache restoration, pause review, and a real JSON download. The test judgment was confined to an isolated browser profile and its cache was cleared; no human annotation or perceptual correctness is claimed. A read-only rule-consistency audit found zero stored-label or mapped-visual discrepancies across all 1629 canonical entries. The audit checks existing pure rules using stored parameters and never corrects data automatically.

# 35. Milestone 5.6 - Global timing and continuous F0 validation

The canonical numeric `word.pause_before` now means global chronological spacing, distinct from semantic `word.style.pause_before`. No separate `timing.gap_before` field is introduced: the established schema field remains the single authoritative raw gap. Temporal analysis sorts an independent view by `(start, end, id)` and computes current start minus preceding end. The first valid entry has null gap. Stored transcript, segment hierarchy, IDs and timestamps are preserved. ASR segments organize captions/transcription; they are not acoustic pause boundaries.

Negative differences within 1e-6 seconds are zero gaps, with a relative 1e-9 tolerance at the epsilon boundary for decimal subtraction roundoff. Meaningful overlap has zero silence gap and positive `word.overlap_before`; signed evidence is retained in the comparison report. Invalid/missing timestamps have unavailable gaps and are excluded from adjacency. The canonical schema still rejects overlapping stored children; the independent measurement API can describe overlap without pretending it is silence.

Segment fallbacks have reliable coarse ASR segment start/end, not internal word timing. They participate as whole spoken intervals, preventing the entire fallback duration from becoming an inferred pause before the following word. They remain ineligible for speech-style detection and acoustic word measurements. Eligibility is otherwise unchanged. A measurement above D_space does not prove a perceptually meaningful pause.

D_space remains exactly **0.4599999999999938 s**. The accepted pre-correction value is pinned by `pause_reference_seconds` in `config/speech_style.yaml`; the existing quantile strategies are preserved as provenance. Global gap distributions are reported but do not re-resolve that threshold. The supplied recording changes from **1 to 89 pause labels**, with 88 added cross-segment labels and 126 raw above-threshold candidates (89 eligible). Only gaps, their statistics, pause flags/markers and related reports change. There is no new ASR, RMS or production pitch extraction for this correction. Pitch normalization, colors, emphasis, RMS normalization/weights, extension, and lexical punctuation remain unchanged.

The original 590.02-635.08 s debug excerpt and its WAV remain unchanged. Its JSON copies corrected full-source gaps/labels/markers by canonical ID, without recalculating gaps after rebasing or selecting a new window. Full thresholds, normalization, gap semantics and isolated F0 mode are inherited. The first debug gap may describe context before the clip.

`backend/continuous_pitch.py` implements one full-waveform librosa pYIN call, including global Viterbi tracking, after one 16 kHz mono feature decode. It does not restart per word or chunk. The actual existing backend is pYIN (aubio could not build on the Windows environment); no neural model or backend substitution is introduced. Its parameters match the isolated extractor: 1024 samples/frame, 160 samples/hop, center=False, no padding, 65-600 Hz, voiced probability >= 0.5, and frame RMS > 0. Frames use explicit **center timestamps** `(frame_start_sample + 512)/16000`, starting at 0.032 s on a 10 ms grid. Only complete frames are analyzed. A word aggregates centers in the half-open `[start,end)` interval, with no added context. Its F0 is the median of reliable voiced frames; unvoiced/invalid frames contribute no zero Hz. Counts/fraction include all frame centers in that interval. Intervals with no valid frames have null F0. Fallbacks remain unavailable.

`data/processed/speech_full_f0_track.npz` stores timestamps, F0 (NaN unavailable), probabilities, a reliable-voiced boolean mask, frame RMS, and JSON metadata including source/waveform hashes, configuration, timing, reliability and aggregation rules. Load with `PitchTrack.load`; `aggregate_pitch(track,start,end)` reuses it for arbitrary intervals. Future syllable timestamps can reuse this same acoustic track if adopted; no syllable timestamps or alignment are implemented now.

`config/audio_features.yaml` centrally selects `mode: isolated` (production default) or explicit experimental `continuous`. `enrich_timeline` runs one tracker and aggregates all intervals in continuous mode; normal preprocessing then recomputes full pitch statistics, emphasis thresholds using the existing quantile strategy, and visual mapping. Changing the experimental config and running preprocessing is a new analysis, not an in-place migration of accepted data. Do not independently calibrate the debug subset. The isolated extractor remains available for A/B comparisons.

Migration criteria were recorded in `config/continuous_validation.yaml` before inspecting full continuous results: at least 5 percentage points of overall and <0.5 s coverage improvement, at most 2 points increased boundary-estimate rate, at most 5 points increased >12-semitone successive-estimate jump rate, accurate 220/440 Hz synthetics, deterministic timing/aggregation, reusable architecture, and human listening review. Boundary/jump flags are diagnostic evidence, not automatic error labels. **Production remains isolated** because listening judgments are unavailable. Improved coverage alone does not establish perceptual superiority. Exact results and technical recommendation are in the 5.6 report.

Run from the repository root:

```powershell
.\.venv\Scripts\python.exe scripts/extract_continuous_pitch.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v > data/validation/milestone_5_6_python_tests.txt 2>&1
node --test tests/test_renderers.cjs tests/test_generated_timeline.cjs tests/test_mapped_renderers.cjs tests/test_validation_page.cjs > data/validation/milestone_5_6_frontend_tests.txt 2>&1
.\.venv\Scripts\python.exe scripts/validate_foundation.py
.\.venv\Scripts\python.exe scripts/serve.py --port 8000 --bind 127.0.0.1
```

Full continuous pYIN is CPU/memory intensive for this 17-minute recording; the compact cache avoids repeating it for every report. The generator verifies the audio fingerprint before using a cache and preserves pre-correction timelines, detection/visualization reports, debug metadata and the earlier event package under `data/validation/legacy_milestone_5_5/`. That directory is an immutable baseline; archived timeline audio URLs describe their original processed-file location. Regeneration compares with the same archive. Historical 5.5 reports remain untouched. Current output is `milestone_5_6_report.json/.md`, `milestone_5_6_pause_comparison.json`, `f0_legacy_vs_continuous.json`, `f0_continuous_review_examples.json`, `rms_top_events.json`, and the active event package/summary.

Open **http://127.0.0.1:8000/frontend/validation.html**. The same validation application now offers new global pauses, legacy/continuous F0 A/B tables (Hz, fraction, frame counts and differences), and top RMS/first-minute review. Earlier sample selection and clips are retained with refreshed production fields. Saved/exported judgments include comparison data and are scoped to a new dataset fingerprint; no old annotation is relabeled as a new judgment. The production iframe preview shows the current corrected timeline. Clips are native-rate/channel float WAVs without normalization or DSP.

RMS review contains top-30 metadata, every weight-900 entry, clips for the top 15, and three first-minute windows. The global RMS maximum is **you at 554.46-554.60 s** (0.12329573070605578), outside the initial minute. One top-30 entry and one weight-900 entry occur in the first minute. No supplied applause boundaries or listening judgments establish contamination; it remains unresolved and requires manual listening. No applause removal, denoising, first-30-second deletion, RMS min/max change or quantile font-weight mapping is performed.

The regression suite includes global same/cross-segment spacing, deterministic tie order, fallback/missing timing, tiny/meaningful overlap, unchanged-threshold pause detection, debug rebasing, 220/440 Hz, silence and tone-silence-tone, half-open frame aggregation, determinism and one-tracker-call checks. Both caption conditions, seeking/switching, byte-range serving and the existing validation workflow remain covered. Current units remain word-level; this milestone stops before Milestone 6.

# 36. Milestone 5.7 - Minimal researcher listening validation

Historical tooling description: human review is superseded by Milestone 5.7R in section 37. The English interface and hidden-estimate plausibility question required a workflow reset. The acoustic measurements remain valid and unchanged. Do not use this older workflow or its annotations for the corrected review.

Milestone 5.7 adds human-review tooling only. It is an engineering/perceptual sanity check by the researcher, not a DHH user study, accessibility evaluation, preference/usability/comprehension-benefit assessment, or hypothesis test. No human results are invented. Production global gaps, the exact D_space, 89 pause labels, isolated F0, colors, RMS min/max weights, other style labels, transcript and source/debug audio remain unchanged. Continuous F0 migration is a separate decision requiring explicit later approval. No Milestone 6 work is included.

From the repository root:

```powershell
.\.venv\Scripts\python.exe scripts/prepare_human_validation.py
.\.venv\Scripts\python.exe scripts/serve.py --port 8000 --bind 127.0.0.1
```

Open **http://127.0.0.1:8000/frontend/validation.html?review=milestone_5_7**. The ordinary validation URL still opens the 5.5/5.6 diagnostic workflow.

The deterministic set contains **56 unique canonical events**, merging 63 category memberships: 12 continuous-only F0, 8 disagreements, 12 new pauses, all 15 weight-900 entries, 8 emphasis and 8 extension. Every applicable question appears together in one task so overlapping events need only one listening pass. Sampling quotas, strata and project decision rules are recorded in `config/human_validation.yaml`; per-category methods, populations and selections are in `milestone_5_7_review_set.json`. Continuous-only selection uses three per duration stratum (<0.2, 0.2-0.3, 0.3-0.5, >=0.5), favoring two supported and one single-frame example when available. Pause selection uses four per near/medium/large gap stratum. Disagreements interleave absolute/relative extremes. Emphasis/extension include near/strong positives and duration/RMS/syllable-count diversity while sharing selected events where possible.

The set reuses **42 existing validation clips** and adds **14 necessary context clips** under `audio/milestone_5_7/`. Later preparation reuses those prepared clips, produces the identical package, and preserves the dataset fingerprint. Clips retain native samples without normalization/DSP. Pause context includes the previous word, the gap and the target. No STT, RMS or F0 extraction is repeated. Preparation verifies SHA-256 equality of production artifacts/configurations and source audio.

Blind mode is the recommended default. It hides automatic labels, full F0/support values, thresholds and mapping before submission; the styled-caption preview is unavailable because it would disclose answers. For disagreement questions, only anonymous A/B candidate Hz values are shown so the comparison is answerable; method identities remain hidden. A/B order is deterministic per canonical ID and is exported unchanged. Target context shows previous word, highlighted TARGET and next word, with [GAP] for pause tasks, without an automatic pause label. For continuous-only tasks, assess voicing first; if the hidden estimate cannot be judged, choose cannot judge, or deliberately use diagnostic mode. Diagnostic mode shows automatic values before submission and the export records that exposure. After submitting all applicable answers, **Reveal automatic values** exposes the source measurements and decisions. Moving to another event resets reveal. Blind mode is optional and does not constitute a formal controlled study.

Answer the applicable questions, optionally add a note, then click **Submit judgments**. Changes autosave as drafts; drafts do not count as completed until submitted. Progress displays current/total, category tags, completed and remaining counts, without aggregate accuracy. Cache and position are scoped to the dataset fingerprint. Previous/next and event selection work normally. With focus outside form fields, Space plays/pauses, arrow keys navigate, and number keys answer the first unanswered question. Keyboard use is optional.

**Export annotations** downloads `milestone_5_7_annotations.json`, including review version, null reviewer by default, dataset/source provenance, canonical IDs, all category labels, structured judgments, optional notes, A/B order and blind/diagnostic exposure. Both drafts and submitted answers are exported; the analysis recomputes completion instead of trusting the exported counter. No database or server save endpoint is used. Export before clearing browser storage. Save the downloaded file under `data/validation/` manually; the application never writes production files.

After real listening and export, analyze:

```powershell
.\.venv\Scripts\python.exe scripts/analyze_human_validation.py --review-set data/validation/milestone_5_7_review_set.json --annotations data/validation/milestone_5_7_annotations.json
```

The script writes `milestone_5_7_results.json/.md`. With no annotation file it explicitly reports **HUMAN REVIEW NOT COMPLETED** and no human finding. Below 90% fully completed unique tasks, status is **INSUFFICIENT HUMAN VALIDATION**, with **MORE_VALIDATION_REQUIRED** and no migration recommendation. Invalid judgments, category mismatches, duplicate/unknown IDs and incompatible dataset/A/B provenance are rejected. Cannot-judge responses are reported and excluded from judgeable rate denominators; zero denominators remain null. Analysis verifies that protected production artifacts still match preparation.

Decision support retains all passing technical criteria from 5.6 and requires sufficient human evidence. At >=90% completion, the engineering rules require >=80% plausible-or-questionable continuous-only responses, <=20% clearly implausible, and continuous-preferred plus both-plausible at least as common as legacy-preferred. Additional conservative safeguards require at least three judgeable examples in each F0 group and neither-plausible no more common than continuous-preferred plus both-plausible, preventing all-abstention/all-rejection samples from passing. These are documented project rules, not statistical significance or validated research thresholds. The separately reported strict plausible rate counts only plausible responses. Both-plausible responses do not force a method winner.

Possible results are RECOMMEND_MIGRATION_TO_CONTINUOUS, KEEP_ISOLATED, or MORE_VALIDATION_REQUIRED. Even a passing recommendation never changes production mode, thresholds, mappings or timelines. Recommendations distinguish TECHNICAL FINDING, HUMAN LISTENING OBSERVATION, and PROJECT DECISION RULE. Reports summarize pause characterization/ellipsis justification, RMS source and first-minute applause responses, emphasis/extension broad positives and notes. Global gap measurement remains structurally valid even if some cues are not perceptually meaningful; any later threshold semantics review is separate. RMS contamination can suggest future filtering work, but no sample is automatically excluded and min/max mapping stays unchanged. Extension remains a word-level duration-per-syllable proxy.

Until real annotations exist, the shipped results are an explicit pending-review report with 0/56 completed and no migration recommendation. **HUMAN LISTENING REVIEW IS STILL REQUIRED.** Complete the review before choosing a next milestone or requesting migration approval.

Validation commands:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
node --test tests/test_renderers.cjs tests/test_generated_timeline.cjs tests/test_mapped_renderers.cjs tests/test_validation_page.cjs tests/test_human_review.cjs
.\.venv\Scripts\python.exe scripts/check_foundation_browser.py --human-review
```

Synthetic test annotations stay in test memory or an isolated browser profile; they are never saved as human results. The browser check clears its test cache and records UI checks only. Ordinary tests need no new dependencies or model download.

For blind F0 tasks, an initial cannot-judge pitch answer is valid. After submitting the initial judgments, reveal the candidate and revise your pitch assessment if appropriate. Revising after reveal records `automatic_values_seen_before_submission=true` for that revised submission, preserving the distinction between blind initial observations and informed estimate assessment. No second listening pass is required; replay remains optional.

# 37. Milestone 5.7R - Korean review reset and staged F0 evaluation

Historical review workflow: the official corrected review subsequently completed 56/56 tasks and recommended migration. Its source data and annotations remain unchanged. Milestone 5.8 (section 38) implements that explicitly authorized migration; the earlier statements about isolated production describe the pre-migration state.

The corrected human review version and workflow identifier is **milestone_5_7r**, with `UI_language: ko`. The initial 5.7 review interface was superseded because English could introduce interpretation errors and continuous-only F0 plausibility was incorrectly requested while the estimate was hidden. This was an interface/method issue, not invalid acoustic analysis. Human responses must restart from zero. The same 56 canonical events, order, transcript, A/B order and clips are preserved exactly; no resampling or new audio/feature extraction occurs.

```powershell
.\.venv\Scripts\python.exe scripts/prepare_human_validation_reset.py
.\.venv\Scripts\python.exe scripts/serve.py --port 8000 --bind 127.0.0.1
```

Open **http://127.0.0.1:8000/frontend/validation.html?review=milestone_5_7r**. The initial new-version state is event 1/56, completed 0/56, remaining 56, with blank answers and notes. The new local-storage namespace includes `vovi-human-review-milestone_5_7r-` and a versioned dataset fingerprint. Old 5.7 storage is never read or deleted. Once new responses are entered, only the corrected-version progress is restored; resetting the workflow does not repeatedly erase new answers.

All corrected-review controls, instructions, categories, questions/options, messages, progress, and diagnostic labels are Korean. Internal enum codes remain language-neutral. Source transcript content is never translated. See [the Korean listening guide](data/validation/README_KO.md).

Both F0 task types first ask only whether pitch-judgeable voiced speech is heard. Stage 1 must be submitted before any pitch value is revealed, including in diagnostic mode. Continuous-only tasks then show continuous F0, reliable voiced-frame count/fraction and target duration, and enable the post-reveal plausibility question. No-voicing responses never automatically select a pitch judgment. A/B tasks show anonymous numbers and reference-tone controls after Stage 1; method identities remain hidden until the comparison judgment is submitted. Changing the voicing answer invalidates the subsequent stage and clears its pitch/preference answer. Partial stages/drafts do not count as completed.

Reference tones use local Web Audio oscillators: exact unrounded measured frequency, sine waveform, 0.8 seconds, peak gain 0.04 and 30 ms fades. They require a click, pause source playback first, do not loop or stack, and are never saved as production audio. Null/nonfinite/nonpositive or out-of-configured-range F0 disables playback. The Korean help explains that a pure sine is a frequency aid, not human voice timbre or intonation.

Export downloads **milestone_5_7r_annotations.json** with review/workflow version, Korean language, 56-event/dataset provenance, judgments, notes, staged submission/reveal information, diagnostic exposure, A/B ordering and reference-tone usage. Save it under data/validation and run:

```powershell
.\.venv\Scripts\python.exe scripts/analyze_human_validation.py --review-set data/validation/milestone_5_7r_review_set.json --annotations data/validation/milestone_5_7r_annotations.json
```

Analysis uses the new filename by default and rejects incompatible old annotations. It writes separate `milestone_5_7r_results.json/.md`, preserving old results. Existing completion/migration decision criteria are unchanged: >=90% complete tasks (51/56), existing technical criteria, judgeable F0 safeguards and the documented plausibility/preference rules. Corrected judgeability requires voiced-speech evidence and a post-reveal assessment. Uncertain voicing or a contradictory no-voicing/plausible response is excluded from the primary acceptance denominator; no-voicing plus clearly implausible counts as a rejection. Missing post-reveal answers never become positives. Complete response provenance, exclusion IDs and raw stage counts remain inspectable.

Production source/full/debug audio and timelines, acoustic features (including continuous diagnostics), word timestamps, global gaps, thresholds, all style labels and visual mappings remain unchanged and are checked by SHA-256. Isolated F0 remains production. No migration, tuning, RMS remapping, filtering or Milestone 6 work occurs. No human judgments are fabricated; shipped corrected results are explicitly pending with zero completed tasks. Human listening must now restart from the beginning.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
node --test tests/test_renderers.cjs tests/test_generated_timeline.cjs tests/test_mapped_renderers.cjs tests/test_validation_page.cjs tests/test_human_review.cjs tests/test_human_review_ko.cjs
.\.venv\Scripts\python.exe scripts/check_foundation_browser.py --korean-review
```

Tests cover Korean display/enum mapping, old-storage isolation, identical event selection, staged F0 and anonymous A/B gating, reference oscillators, incompatible annotation versions, missing post-reveal responses, judgeability, new export provenance and production preservation. Browser tests run in an isolated profile with clearly automated test responses; they never write a human annotation file or analyze those test responses as human results.

# 38. Milestone 5.8 - Continuous F0 production migration

**Production F0 now uses continuous full-audio tracking.** Continuous tracking was selected as the production method after technical comparison and researcher listening validation. The official `milestone_5_7r_results.json` recorded RECOMMEND_MIGRATION_TO_CONTINUOUS with 56/56 completed (100%). The migration verifies the official version, completion and dataset, recomputes the decision from the genuine exported annotations, and verifies reviewed source hashes before changing production. This was engineering validation, not a formal user study or scientific proof of superiority. No Milestone 6 alignment is implemented.

The central `config/audio_features.yaml` mode is now `continuous`. Standard preprocessing needs no separate diagnostic command:

```powershell
.\.venv\Scripts\python.exe scripts/preprocess_audio.py --input data/audio/speech_full.wav --output data/processed/speech_full_timeline.json
```

For a new recording, preprocessing performs one ASR pass, global timing, one continuous full-waveform pYIN tracker call, word aggregation, raw RMS/duration, full-source detection and visual mapping. It never restarts tracking per word. Source/waveform hashes, mode, backend settings, frame clock and aggregation are recorded. Future syllable timestamps can reuse a continuous track if introduced in a separately authorized milestone; no syllable timestamps or features are created here. The isolated extractor and explicit `mode: isolated` configuration remain available for reproduction/comparison; that mode is no longer the standard preprocessing default. `AudioFeatureConfig()` retains its isolated helper default for backward-compatible comparison APIs; production preprocessing always loads the authoritative YAML mode.

The controlled migration command is:

```powershell
.\.venv\Scripts\python.exe scripts/migrate_continuous_f0.py
```

It loads the existing NPZ only after verifying source SHA-256, complete pitch settings, sample/frame/hop clock, backend version and reliable voiced data. Invalid caches are regenerated once over the full source without STT. The actual migration reused the existing 102,703-frame cache, without audio/feature re-extraction. It aggregates strict frame centers in [start,end), no padding, with the unchanged pYIN reliability rule. Fallbacks remain unavailable. The four isolated-only pitches become null, with no legacy fallback or interpolation. Production metadata explicitly records continuous mode, cache/source hashes, reliability and timing.

The entire pitch dependency chain was recomputed: continuous word F0/support, full pitch statistics, pitch threshold P using the SAME configured quantile, emphasis, pitch normalization and every word's color/emphasis marker. The old valid/missing counts were 721/908; new production is 835/794 (51.26% coverage), with 118 gained and 4 lost, net +114. Min/median/max change from 101.40847938173854 / 226.34692241356368 / 400.97481460606457 to 101.40847938173854 / 227.65433896553014 / 400.97481460606457 Hz.

P changes from 289.3236599107488 to 288.32854895444115 Hz (-0.9951109563076557 Hz, -0.34394%). RMS emphasis threshold V remains exactly 0.06938726919145753. Emphasis changes from 14 to 16 positives: three added, one removed. Extension remains 61; pause remains 89 at the same D_space. The color rule remains low #83BF9A, median white, high #D35634, with the existing interpolation. 779 colors change, 850 are identical; 117 missing pitches become non-white, and 4 isolated-only values become null/white. One newly valid pitch maps to neutral white, so valid gains and non-white color gains are intentionally reported separately.

All serialized transcript/segment/word timing, duration, derived duration-per-syllable, RMS, RMS normalization/bin boundaries, all 1,629 font weights, extension labels/markers, global gaps/overlaps, pause threshold/labels/markers and marker ordering are exactly preserved. The unchanged native debug WAV retains 590.02-635.08 s source bounds. Its 91 shared entries copy production F0/support, labels and visual mapping by canonical ID, while timestamps and serialized durations retain their prior rebasing. Full/debug thresholds and normalization are identical; no debug calibration or audio analysis occurs.

Pre-migration data are preserved under `data/validation/milestone_5_8_isolated_archive/`, with exact affected files at their original relative paths and a manifest containing old hashes, mode, pitch statistics, thresholds, emphasis IDs and mapping metadata. No entire-repository copy or overwrite of earlier archives occurs. This preserves the exact reviewed isolated baseline for historical tests and reproduction. Historical human review sets/annotations and diagnostic comparisons remain frozen; their old pitch values are not relabeled as continuous production data.

Migration stages all outputs before replacement, validates schemas/rules/invariance, and rolls back on a caught multi-file commit failure. Sibling staging preserves normal inherited repository permissions on Windows (private Python temporary directories would restrict replacement-file access). Individual replacements are atomic; this is not an OS-wide atomic transaction across files. A repeated migration verifies stored production hashes/full-debug consistency and returns **already migrated / no-op**, without rewriting production or adding archives.

Reports: `data/validation/milestone_5_8_report.json/.md`, `milestone_5_8_emphasis_diff.json`, and `milestone_5_8_color_diff.json` contain authorization/provenance, old/new statistics, exact event transitions, every color comparison, representative examples and invariance. The full/debug detection/visualization reports and debug metadata have been refreshed. Final test/browser evidence is recorded separately and included in the main report:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
node --test tests/test_renderers.cjs tests/test_generated_timeline.cjs tests/test_mapped_renderers.cjs tests/test_validation_page.cjs tests/test_human_review.cjs tests/test_human_review_ko.cjs
.\.venv\Scripts\python.exe scripts/check_foundation_browser.py --production-migration
.\.venv\Scripts\python.exe scripts/migrate_continuous_f0.py --finalize-report
```

Open the unchanged replay UI at http://127.0.0.1:8000/frontend/?timeline=../data/processed/speech_debug_timeline.json&debug=1 using scripts/serve.py. Only STT remains white/500 plain segment pop-on with no added cues. Ahn consumes continuous production colors and recomputed emphasis alongside unchanged RMS weights, extension/pause cues and word paint-on. Full-recording browser spot checks cover newly colored F0, added emphasis, lost pitch returning to white, pause, extension and weight 900. No renderer acoustic calculations or visualization-rule changes were introduced.

# 39. Milestone 6 — Korean syllable timestamps only

Milestone 6 adds an audio/text forced-alignment layer beneath canonical words. It does not compute syllable F0, RMS, extension, emphasis, pitch colors or font weights. The Milestone 5.8 word-level transcript, timestamps, global gaps, continuous F0/cache, RMS, duration proxy, detection, normalization and visual properties remain unchanged. Ahn and Only STT still render words. Alignment-only units are explicitly gated by `unit_type`; legacy authored visual units retain their existing behavior. No Milestone 7 mapping is implemented.

`backend/syllable_alignment.py` defines an alignment-provider interface independent of third-party objects. The real provider uses Hugging Face Transformers `Wav2Vec2ForCTC` emissions and an exact constrained CTC Viterbi path for the supplied canonical text. It never decodes a new transcript. Model: [kresnik/wav2vec2-large-xlsr-korean](https://huggingface.co/kresnik/wav2vec2-large-xlsr-korean), pinned revision `b4cd6581831294176816979e497b47578e23fed8`. This is a Korean wav2vec2 alignment implementation, not a claim to reproduce the paper's exact model. The model dictionary, blank/delimiter IDs, vocabulary hash, resolved revision, library versions, device and dtype are recorded in the cache/report. The default device is CPU, float32, 16 kHz, four Torch threads and deterministic evaluation.

The full recording is authoritative. Each canonical segment is one computational window, with configurable 150 ms audio context on each side, truncated only by source bounds. No per-word model reset occurs. The cache records exact sample-derived window boundaries. The exact CTC trellis includes label states and blank states. Internal blank-path states are assigned to the preceding target (token self-loop ownership); structural delimiter targets retain inter-word path ownership. Leading/trailing blanks are excluded, and source/word bounds never determine unit duration. The model's convolution stride/receptive field maps path frames to source-audio timestamps. This avoids mistaking isolated 20 ms label peaks for complete forced-alignment intervals. Model path boundaries remain approximate and require listening inspection; they are not phonetic ground truth. Debug units inherit full-recording units and subtract the clip offset; unit diagnostics retain the source clock. Debug audio is unchanged and no independent debug alignment runs.

Each precomposed Unicode Hangul block U+AC00–U+D7A3 is one `hangul_syllable` unit. The original word text is reconstructed exactly, including punctuation. Latin letters, digits, symbols and canonical Jamo are retained as `other_grapheme`, punctuation as `punctuation`, and internal whitespace as untimed structural `separator` entries. All non-Hangul entries are non-alignable with null timestamps. No English syllabification or written-digit pronunciation expansion is performed; mixed/numeric words do not claim complete spoken-syllable coverage.

Character mapping is explicit: canonical segment position, canonical word position, word/unit ID and model-token positions are retained. Punctuation/non-Hangul characters are omitted from acoustic targets without losing their canonical positions. Structural spaces, including internal whitespace inside a coarse segment-fallback word, use the verified model delimiter without receiving acoustic syllable timing. Direct Hangul-block vocabulary entries are preferred. If absent, a block can expand internally to NFD Jamo only when all constituent tokens are supported, then measured Jamo spans are aggregated back to the original Hangul block. Exposed units never become Jamo. Unsupported dictionary entries remain null. NFC is used internally without altering canonical text; canonical decomposed Jamo remain explicitly non-Hangul entries rather than silently rewriting the transcript.

`config/alignment.yaml` records alignment settings independently of speech-style thresholds. Aligned units contain ID, exact text, type, canonical position, alignability, measured start/end and provider diagnostics. They contain no acoustic/style/visual features. Failed alignment has `status: unaligned`, null start/end and an explicit reason. A word-level proportional split is not treated as forced alignment because it does not measure actual syllable boundaries in audio. No interpolation, copied word interval, equal-duration split or timing fallback is used.

The stored score is the mean target-token posterior over label-state frames on the constrained CTC path, not calibrated confidence in boundary accuracy. Associated blank-state probabilities do not inflate that score. The configured 0.01 posterior floor rejects negligible target evidence; it is an engineering filter, not a published quality threshold. Missing scores stay null. Invalid, nonmonotonic/overlapping, low-evidence or far-outside-word candidates are rejected with their original candidate timings retained in diagnostics. Word-bound tolerance is explicitly 80 ms; overlap epsilon is 1 ms. Canonical word/segment boundaries are never moved, nor are major deviations clamped. Reports distinguish accepted-unit timing metrics from rejected-candidate deviations, exact versus tolerance bounds, and failures by reason. Reported runtime covers chunk inference/CTC/mapping, excluding model startup and audio decoding.

The JSON alignment cache contains audio SHA-256, the canonical timeline hash excluding only alignment additions, model/revision, config hash, software versions, algorithm version, canonical/token mappings and a unit-payload hash. Any identity/payload mismatch regenerates alignment. Reuse needs no model load. CPU evaluation requests deterministic Torch algorithms; reproducibility remains subject to numerical/library/hardware differences, all recorded in provenance.

Install optional real-model dependencies and explicitly download the pinned model once:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-alignment.txt
.\.venv\Scripts\python.exe scripts/align_syllables.py --download-model-only --allow-model-download
```

Enrich the current analyzed timeline, preserving STT/acoustic/detection/visual fields:

```powershell
.\.venv\Scripts\python.exe scripts/align_syllables.py --audio data/audio/speech_full.wav --timeline data/processed/speech_full_timeline.json --debug-timeline data/processed/speech_debug_timeline.json --cache data/processed/speech_full_syllable_alignment.json
```

The script validates invariance and schemas, archives pre-alignment full/debug JSON once under `data/validation/milestone_6_pre_alignment_archive`, and stages all replacements before an atomic per-file commit with rollback on a caught failure. Existing migration archives and human review artifacts are retained. Reports are `milestone_6_alignment_report.json/.md`, `milestone_6_alignment_failures.json` and `milestone_6_inspection_set.json`. Coverage is stratified by syllable count and duration. The 95% coverage goal is a project engineering target, not scientific validation; measured coverage and rejected/missing intervals are reported without invented timing.

Normal research preprocessing includes alignment after unchanged word-level detection/mapping; the model must already be cached, or downloading must be explicitly enabled:

```powershell
.\.venv\Scripts\python.exe scripts/preprocess_audio.py --input data/audio/speech_full.wav --output data/processed/speech_full_timeline.json
# Recovery/development: append --skip-syllable-alignment.
# First-use download during preprocessing: append --allow-alignment-model-download.
```

For backward-compatible model-free library callers, `preprocess_audio()` performs alignment when an `alignment_config` is supplied. The standard CLI always loads the enabled central alignment configuration unless skipped. Normal automated tests use synthetic acoustic emissions/mocked providers and download nothing; a real saved artifact test verifies actual output without a model. The expensive real-model test is opt-in with `VOVI_REAL_ALIGNMENT=1`.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
node --test tests/*.cjs
.\.venv\Scripts\python.exe scripts/check_foundation_browser.py --syllable-alignment
.\.venv\Scripts\python.exe scripts/serve.py --port 8000 --bind 127.0.0.1
```

Inspection URL: **http://127.0.0.1:8000/frontend/alignment.html**. The small stratified inspection set includes short/long, low-score, partial, mixed and boundary cases rather than only easy words. Context, whole-word and aligned-syllable playback use the original recording through byte-range serving with no audio DSP. Model diagnostics are separately collapsed. Korean judgments and notes are saved only when the researcher chooses them and can be exported as `milestone_6_alignment_judgments.json`. Automated browser checks do not create human judgments. **Alignment tooling completion and manual listening validation completion are separate:** no human validation is claimed without actual collected responses.

The authoritative run on the current recording aligns **3,659/4,752 written Hangul blocks (77.00%)**, leaving 1,093 explicitly unaligned. Valid word-timestamp coverage is **76.64%**, below the 95% engineering target. There are 966 fully aligned Hangul-bearing words, 515 partial words and 129 completely unaligned Hangul-bearing words. Failures include 575 candidates beyond the 80 ms word tolerance, 513 below the configured target-posterior floor and five unsupported dictionary blocks. Accepted units have zero negative/zero durations, ordering violations or overlaps; 651 extend beyond exact word bounds within tolerance, and 102 extend beyond approximate segment bounds. Median path duration is 100 ms, with 330 intervals shorter than 40 ms requiring particular inspection. All 91 shared debug words inherit full units. The 40-word inspection set and tooling are complete, but **manual boundary validation is pending and the coverage target is not met**. These limitations are preserved in the report rather than hidden through timing fallback or threshold changes.

# 40. Milestone 6.5 — Alignment validation, diagnosis and recovery experiments

**Superseded for human review by Milestone 6.5A / `milestone_6_5r` below.** The original review URL and annotations are invalid because native compressed-audio seeking did not reach the requested source samples. Historical experiment artifacts remain intact. Do not run the old preparation/finalizer to certify listening playback; use the corrected integrity workflow below.

**Milestone 6 infrastructure is complete; alignment quality acceptance remains pending/under validation.** The 77% baseline was not inflated using synthetic fallback. Milestone 6.5 never automatically promotes an alignment policy, changes the production 80 ms tolerance/0.01 posterior floor, or alters any production timeline, cache, transcript, timing, F0, RMS, duration proxy, detection, colors, weights or markers. Source audio remains unchanged. It adds no syllable acoustic features and does not begin Milestone 7.

`milestone_6_5_baseline_manifest.json` hashes production/evidence/configuration/audio and the word renderer. Exact full/debug timelines, syllable cache, alignment config, alignment report and failure report are preserved at their relative paths under `data/validation/milestone_6_5_baseline/`. Every preparation/analysis run verifies these hashes. Earlier Milestone 6 evidence is never overwritten. Diagnostic settings and decision rules live separately in `config/alignment_validation.yaml`; production preprocessing never reads that file.

`milestone_6_5_unit_diagnostics.json` has one record per written Hangul syllable. It preserves candidate and applied times, original failure reason, explicit token mapping, source windows/padding, target posterior, word/segment deviations, adjacent-word intersections, short-duration flags and word alignment state. Exclusive primary classes coexist with secondary causes. Boundary subtype priorities do not discard side-of-boundary geometry: all subtypes and raw before/after deviations remain available. Numeric bin comparisons use 1 ns floating-point tolerance; binary rounding of a 20 ms frame is not counted as an interval below 20 ms. All five unsupported blocks are checked against the pinned tokenizer's complete dictionary (including added special tokens), NFC and NFD constituent tokens; genuine dictionary limitations stay unsupported rather than changing the transcript.

Tolerance sensitivity uses 80/100/120/150/200 ms; posterior sensitivity uses 0.001/0.005/0.01/0.02/0.05. Existing acoustic candidate timings are reused exactly. New candidates need valid mapping/path evidence, positive source-window intervals, sufficient posterior, canonical monotonicity and no conflicting adjacent-word reference overlap over 1 ms. Existing eligible baseline units are protected from displacement by a new candidate. Reference-word intersections are consistency flags, not proof of incorrect acoustic alignment. The unchanged baseline already has some such conflicts; reports distinguish existing conflicts from new ones. A larger eligibility count is explicitly **not confirmed recovery**.

The conservative soft-boundary variants use configurable maxima of 120/150/200 ms, the existing posterior floor and neighbor/ordering checks, plus an interval entirely inside its canonical segment. Hard-tolerance variants use the padded computational chunk. This additional soft-policy segment guard can remove previously accepted units; losses are reported rather than hidden. Segments and Whisper words are approximate references, not acoustic ground truth. These are isolated experiments, not changes to production rules. Counterfactual timelines and caches are stored only under `data/validation/milestone_6_5_experiments/` and carry diagnostic-only provenance. Their audio paths reference the unchanged original WAV.

Context comparison uses real full-recording alignment at 0/150/300 ms padding. The saved 150 ms run is the verified baseline; 0 and 300 ms reuse the same pinned model/revision, dictionary, canonical text, algorithm, dtype/device and posterior threshold. Only computational context changes. Reports include runtime, coverage/failure counts, structural checks and per-unit same/new/lost/materially shifted timing. Approximate agreement uses a predefined 20 ms tolerance (one model stride). No separate STT, F0, RMS or detection runs occur.

Prepare the 50-word stratified review and model-free policy diagnostics:

```powershell
.\.venv\Scripts\python.exe scripts/prepare_alignment_validation.py
```

Run the explicit real-model context experiments with the already cached model; no new download is required:

```powershell
.\.venv\Scripts\python.exe scripts/prepare_alignment_validation.py --run-padding-experiments
```

The review set deduplicates words while satisfying accepted-normal, short, boundary-near, 80–150 ms rejected, >150 ms rejected, low-posterior, partial and unaligned quotas. It also includes syllable-count and short/long duration strata. Selection is deterministic for the same baseline/configuration. The UI displays canonical words and candidate/applied timing without pre-judgment labels such as “FAILED”. A simple timeline shows overflow relative to reference word bounds. Context, whole-word and every available CTC candidate—including currently unaccepted candidates—can be auditioned from original audio, without DSP or time stretching. Exact candidate playback is separate from surrounding-context playback. Technical failure categories/posteriors are revealed after submission.

```powershell
.\.venv\Scripts\python.exe scripts/serve.py --port 8000 --bind 127.0.0.1
```

Open **http://127.0.0.1:8000/frontend/alignment.html?review=milestone_6_5**. The Korean questions cover accepted boundaries, short intervals, CTC-versus-word disagreement, low posterior and partial alignment. Separate per-candidate judgments prevent a favorable whole-word answer from being silently applied to every missing syllable. Notes permit liaison, hesitation, laughter/applause, pronunciation reduction and early/late boundary observations. Incomplete work auto-saves under a dataset-specific `vovi-alignment-6-5-` namespace, isolated from Milestone 6 and 5.7R. Stable English enums are exported; Korean labels are presentation only. Editing a submitted response makes it a draft until explicitly submitted again.

Export **milestone_6_5_annotations.json**, save it under `data/validation/`, then analyze genuine human responses:

```powershell
.\.venv\Scripts\python.exe scripts/analyze_alignment_validation.py `
  --review-set data/validation/milestone_6_5_review_set.json `
  --annotations data/validation/milestone_6_5_annotations.json
```

Without annotations the result explicitly remains `MORE_VALIDATION_REQUIRED`, with null human plausibility/acceptable rates. Analysis validates version/dataset/IDs/enums, excludes drafts and cannot-judge responses from judgeable denominators, preserves notes, stratifies boundary preferences and relates low-posterior judgments to actual scores. Broad acceptable rate is an engineering sample statistic, not scientific accuracy.

Decision criteria were defined before experiment results: at least 90% review completion, at least five judgeable newly eligible candidate judgments, at least 80% plausible, at most a 10 percentage-point drop relative to accepted-sample quality, at least five percentage points of absolute coverage gain for a word-bound recovery policy, zero new neighbor conflicts and zero ordering/overlap violations. These are project rules, not scientific significance. Posterior lowering additionally requires favorable direct lower-posterior candidate evidence; it cannot be chosen for coverage alone. Recommendations never write production and always require a separate authorized migration.

Artifacts: `milestone_6_5_diagnostic_report.json/.md`, `milestone_6_5_results.json/.md`, per-unit diagnostics, review set, baseline manifest/archive, isolated policy/padding outputs and browser/test evidence. Normal tests use synthetic cases/mocks, including 70/90/160 ms deviations, neighbor conflicts, read-only thresholds, isolated padding outputs and genuine-annotation validation. Browser automation uses explicitly synthetic temporary-profile responses, clears them, and never writes a human annotation file or counts them as researcher listening evidence.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
node --test tests/*.cjs
.\.venv\Scripts\python.exe scripts/check_foundation_browser.py --alignment-validation
.\.venv\Scripts\python.exe scripts/finalize_alignment_validation.py
```

The finalizer verifies saved test logs, browser evidence, all three padding runs and their constant model/transcript/tokenization/algorithm/threshold identities, then records the 39 tooling checks in the diagnostic report. Run it after preparation and checks; a later preparation refreshes diagnostic reports and requires finalization again. Tooling completion never marks perceptual alignment quality accepted.

**HUMAN ALIGNMENT REVIEW IS STILL REQUIRED BEFORE ANY RECOVERY POLICY IS PROMOTED.**

# 41. Milestone 6.5A — Playback integrity fix

The original file named `speech_full.wav` actually contains ID3 MPEG Layer III audio. The first canonical review word and stored absolute timestamps were correct, but Chrome's native seek reported the requested time while captured playback samples matched source audio approximately 2.4–2.6 seconds earlier. The old browser check measured `currentTime` only, so its playback PASS did not establish source-content integrity. Reproduction evidence is `data/validation/milestone_6_5_playback_reproduction.json`.

The corrected review uses **Option B: sample-exact FLOAT PCM WAV excerpts**. The original production audio remains byte-identical. Clips retain the source sample rate/channels and exact decoded samples, with no resampling, normalization, time stretching or acoustic feature generation. The same 50 canonical words, transcript, word times and candidate/accepted absolute syllable intervals are retained.

Each corrected event explicitly stores `canonical_id`, its full-source absolute word/context/syllable times, the PCM clip's `source_start_frame` / `source_start_abs`, and separate `*_local_start/end`. Browser time always means clip-local time: **local = absolute − source_start_abs**, applied once. Production debug-rebased times are excluded. The normal UI explains that its player clock is clip-local while displayed event times are full-source absolute. Developer mode (`&debug=1`) shows all coordinate pairs, source hashes and the clip origin. Media playback awaits metadata and the completed seek; rejected candidates use their own intervals. One original canonical word has zero duration; its whole-word button is disabled and explained, rather than inventing timing.

```powershell
.\.venv\Scripts\python.exe scripts/prepare_alignment_playback_fix.py
.\.venv\Scripts\python.exe scripts/validate_alignment_review_set.py
.\.venv\Scripts\python.exe scripts/check_foundation_browser.py --alignment-validation
```

Corrected URL: **http://127.0.0.1:8000/frontend/alignment.html?review=milestone_6_5r**. Specific event navigation is `&item=0` (zero-based). The old `review=milestone_6_5` URL is blocked. Old JSON files and annotations are preserved and marked invalid in `milestone_6_5_superseded.json`. New `vovi-alignment-6-5r-` storage never imports old answers; initial completed count is zero with blank judgments. Exports are `milestone_6_5r_annotations.json`, and the analyzer defaults to the corrected validated dataset and writes separate `milestone_6_5r_results.json/.md`. It rejects old-version annotations and review sets.

```powershell
.\.venv\Scripts\python.exe scripts/analyze_alignment_validation.py --annotations data/validation/milestone_6_5r_annotations.json
.\.venv\Scripts\python.exe scripts/finalize_alignment_playback_fix.py
```

The validator checks all canonical IDs/text/times, context containment, exact one-time transforms, interval bounds, syllable ownership, source/timeline/clip identities and every decoded clip sample against its source offset. Chrome checks the first ten items and every category, actual HTTP-decoded source samples, rendered native PCM and playback intervals. ScriptProcessor capture-latency allowances apply only to audit measurements; production tolerance remains 80 ms. Browser automation is **not manual listening**. Actual researcher spot checks remain explicitly pending until genuine feedback is recorded; alignment judgments are not resumed automatically. Detailed status is in `milestone_6_5_playback_fix_report.json/.md`.

THE PREVIOUS MILESTONE 6.5 HUMAN REVIEW VERSION MUST NOT BE USED.
HUMAN REVIEW MAY RESTART ONLY WITH THE CORRECTED REVIEW VERSION.

# 42. Milestone 6.5R — Per-interval listening survey

The corrected PCM review now uses survey schema `per_interval_v1` at the same
`frontend/alignment.html?review=milestone_6_5r` URL. Each playable CTC syllable
candidate has its own heard-sound text field and severity choice: no cut/intrusion,
mild cut/intrusion, clear cut/intrusion, or cannot judge. Listen to the context
and whole word first, then assess the candidate interval. A heard description is
required unless cannot judge is selected. Missing candidate intervals are
explicitly excluded; short intervals retain the `<40 ms` display.

Word-level quality questions are replaced by these per-interval observations.
Submission requires every playable interval in the current item; edits invalidate
submission until submitted again. Drafts and position auto-save under a separate
`vovi-alignment-6-5r-per-interval-v1-` storage namespace. Earlier answers are not
imported, so the new survey starts blank while previously exported files remain
available. The same 50 items, source samples, dataset identity, and playback
coordinates are retained.

Export `milestone_6_5r_interval_annotations.json`, then analyze the exported file:

```powershell
.\.venv\Scripts\python.exe scripts/analyze_alignment_validation.py --annotations data/validation/milestone_6_5r_interval_annotations.json
```

The analyzer validates interval IDs, descriptions, severity enums and submission
completeness, and writes separate `milestone_6_5r_interval_results.json/.md` files.
It reports submitted observations and severity counts by accepted/unaccepted and
short intervals. Drafts do not count as completed, and cannot-judge observations
are excluded from judgeable denominators. These severities are not automatically
translated into the earlier policy-selection votes. No recovery policy is
promoted by this survey, and production alignment remains unchanged.
