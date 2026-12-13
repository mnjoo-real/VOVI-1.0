# VOVI 1.0
### Real-Time Multimodal Speech Visualization for Deaf and Hard-of-Hearing Individuals

**[Research Poster (A0, PDF)](docs/poster_A0.pdf)** · **[VOVI 2.0 (successor project)](https://github.com/mnjoo-real/VOVI-2.0)**

VOVI 1.0 is a wearable research prototype that makes spoken conversation more accessible to Deaf and Hard-of-Hearing (DHH) people.

Speech-to-text captions show *what* was said. VOVI 1.0 also shows *how* it was said and *where* it came from. It turns pitch, loudness, emphasis, pauses, emotion and sound direction into visual cues on a pair of glasses-mounted displays.

The system combines speech processing, machine learning, digital signal processing and embedded hardware.

| | |
| --- | --- |
| **Development period** | 2026 |
| **Research areas** | Affective computing · Digital signal processing · Human-computer interaction · Embedded systems |
| **Language of the speech data** | Korean |
| **Status** | Completed first stage. Continued in [VOVI 2.0](https://github.com/mnjoo-real/VOVI-2.0) |

## Research Poster

<a href="docs/poster_A0.pdf"><img src="docs/poster_A0.jpg" alt="VOVI 1.0 research poster" width="720"></a>

*Click the poster to open the full-resolution PDF. The poster is written in Korean; this README is the English summary of the same work.*

## Research Motivation

Automatic captions show *what* is said, but not *how* it is said.

Spoken language also carries information in its sound:

- Pitch and intonation
- Loudness and emphasis
- Rhythm and pauses
- Emotional expression
- The direction the voice comes from

These cues change how an utterance is understood, but text captions usually drop them.

VOVI 1.0 asks how these extra channels can be shown on a wearable visual interface, alongside the literal words.

## System Architecture

```mermaid
flowchart TD
    A[Audio Input] --> B[Automatic Speech Recognition]
    A --> C[Acoustic Feature Extraction]
    A --> D[Speech Emotion Recognition]
    E[Four-Microphone Array] --> F[Sound Direction Estimation]
    B --> G[Speech Visualization Engine]
    C --> G
    D --> H[Confidence Calibration and Abstention]
    H --> G
    F --> G
    G --> I[Wearable Display Interface]
```

The wearable uses an ESP32-S3 microcontroller to capture audio, communicate and drive the displays. Speech processing and machine-learning inference run on a connected computer.

![The two wearable displays](docs/figures/oled_displays.png)

*Firmware preview of the two 128×64 OLED displays. Left: live caption of Korean speech. Right: sound direction and recognized emotion.*

## Core Technologies

### 1. Speech-Style Visualization

VOVI turns acoustic features of speech into visual caption attributes.

| Acoustic feature | Visual representation |
| --- | --- |
| Fundamental frequency (pitch) | Text color (browser interface) |
| Loudness | Font weight |
| Syllable elongation | Extension markers |
| Emphasis | Emphasis markers |
| Pauses | Pause markers |
| Speech timing | Progressive caption presentation |

The implementation adapts the speech-style captioning method of Ahn et al. (2025) to live speech.

The original method uses statistics from a whole recording. The live system instead uses bounded session statistics, so it never needs future audio.

Korean syllable-level timing comes from CTC-based forced alignment. When syllable alignment is unreliable, the system falls back to word-level timing.

### 2. Speech Emotion Recognition

The speech emotion recognition (SER) pipeline puts a multilayer perceptron on top of a pretrained wav2vec2 encoder. It is trained on Korean emotional speech.

Annotators often disagree about the emotion in a recording. The model keeps this disagreement by learning a probability distribution instead of a single "correct" label.

- Frozen wav2vec2 speech encoder
- 1,024-dimensional utterance embeddings
- MLP classifier with one 64-unit hidden layer
- Seven emotion categories
- Soft-label cross-entropy loss
- Temperature scaling
- Confidence-based abstention

The experiments compare six training-data configurations and three input representations, for 18 conditions in total.

### 3. Uncertainty-Aware Emotion Display

A wrong emotion label can mislead a conversation.

VOVI therefore abstains: it hides the emotion prediction when the model's confidence, or the margin between the top two classes, is too low.

The evaluation measures the trade-off between accuracy and display coverage.

Uncertain predictions are withheld. They are not shown as "neutral".

### 4. Sound Direction Estimation

A four-microphone array on the glasses estimates the rough direction of incoming sound relative to the wearer.

The signal-processing pipeline:

- Fourth-order Butterworth high-pass filter
- Per-microphone noise profiling
- Left–right acoustic energy comparison
- Center-offset calibration
- Threshold-based direction classification

The estimator outputs left, center or right. It outputs "unknown" when the acoustic evidence is too weak.

### 5. Embedded Hardware Integration

| Component | Function |
| --- | --- |
| ESP32-S3 | Embedded control and wireless communication |
| 4 × INMP441 MEMS microphones | Audio capture |
| 2 × 128 × 64 OLED displays | Visual output |
| I2S | Digital microphone interface |
| I2C | Display interface |
| TCP | Computer-to-device data transfer |

Hardware and software communicate through a versioned binary protocol. Processed caption frames are sent over it to the wearable displays.

## Experimental Results

### Speech Emotion Recognition

The SER experiments use 43,975 Korean speech recordings. The held-out test set has 6,585 recordings.

| Metric | Result |
| --- | ---: |
| Accuracy on majority-label test samples | 70.06% |
| Unweighted average recall | 61.09% |
| Macro-F1 | 64.14% |
| Weighted-F1 | 69.35% |

### Selective Emotion Prediction

| Prediction policy | Coverage | Conditional accuracy |
| --- | ---: | ---: |
| No abstention | 100% | 70.06% |
| Calibrated, fixed threshold | 33.5% | 91.13% |
| Calibrated, threshold selected on development set | 74.1% | 78.69% |

Coverage is computed over the full test set. Conditional accuracy is computed over accepted recordings that have a majority-agreed label.

![Emotion recognition calibration](voice-visualization/voice-visualization/fine%20tuning/results/ser-calibration-abstention-2026-10-21/D0_embedding/reliability.png)

*Reliability diagrams before and after temperature scaling (D0 data configuration, embedding input).*

### Sound Direction Estimation

| Microphone configuration | Calibration accuracy |
| --- | ---: |
| Four microphones, initial thresholds | 43.4% |
| Four microphones, fitted thresholds | 79.6% |
| Best two-microphone pair | 84.2% |

These numbers come from calibration recordings. They are not an independent real-world validation.

## Repository Structure

| Path | Contents |
| --- | --- |
| [`docs/`](docs/) | Research poster and README figures |
| [`voice-visualization/`](voice-visualization/voice-visualization/) | Speech visualization, acoustic analysis, SER experiments, browser interface |
| [`D0_embedding/`](D0_embedding/) | Portable SER inference package |
| [`hardware/`](hardware/) | Circuit design and hardware documentation |
| [`hwsw_integration/CPU/`](hwsw_integration/CPU/) | ESP32 firmware and CPU inference integration |
| [`hwsw_integration/MIC/`](hwsw_integration/MIC/) | Microphone experiments and direction estimation |
| [`hwsw_integration/STT/`](hwsw_integration/STT/) | Speech recognition engine experiments |
| [`hwsw_integration/SER/`](hwsw_integration/SER/) | Emotion recognition integration |
| [`hwsw_integration/Ahn/`](hwsw_integration/Ahn/) | Speech-style visualization engine |
| [`hwsw_integration/0_RUN/`](hwsw_integration/0_RUN/) | Integrated prototype launcher |
| [`hwsw_integration/GPU/`](hwsw_integration/GPU/) | Experimental GPU integration plans |

## Documentation and Reproducibility

The repository contains the implementation, configuration files, experiment scripts and evaluation outputs. Module-level guides were written during development and are partly or fully in Korean.

- [Speech visualization](voice-visualization/voice-visualization/README.md)
- [CPU integration](hwsw_integration/CPU/README.md) (partly Korean)
- [Microphone experiments](hwsw_integration/MIC/README.md) (partly Korean)
- [Integrated prototype](hwsw_integration/0_RUN/README.md) (Korean)
- [Hardware documentation](hardware/README.md) (Korean)
- [Getting started](hwsw_integration/GETTING_STARTED_KO.md) (Korean)
- [Emotion recognition model](D0_embedding/README_KO.md) (Korean)

The original speech datasets and large model weights are not redistributed. Firmware build output is not stored; rebuild it with ESP-IDF (`idf.py build`).

## Limitations

VOVI 1.0 is an experimental research prototype.

- SER was evaluated on a recording-level split, not a verified speaker-independent split.
- Sound direction results come from calibration recordings.
- The monochrome OLED displays cannot show the full-color browser visualization.
- The heavier CPU configurations do not always run in real time.
- GPU integration is still experimental.
- No formal user study with DHH participants has been run yet.

## Project Evolution

VOVI 1.0 showed how speech could be represented through several visual and spatial channels at once.

[VOVI 2.0](https://github.com/mnjoo-real/VOVI-2.0) builds on it with two-way communication between Deaf signers and hearing speakers. It adds sign language recognition, an animated signing avatar, speaker-aware processing and a role-specific pair of glasses for each person.

## Reference

Ahn et al. (2025). Visualizing speech styles in captions for deaf and hard-of-hearing viewers. *International Journal of Human-Computer Studies*, 194, 103386. https://doi.org/10.1016/j.ijhcs.2024.103386

## Contact

Minjoo Lee

- [GitHub](https://github.com/mnjoo-real)
- [Research and Engineering Portfolio](https://mnjoo-real-portfolio.vercel.app/)
