
# VOVI 1.0
### Real-Time Multimodal Speech Visualization for Deaf and Hard-of-Hearing Individuals

VOVI 1.0 is a wearable assistive communication research prototype designed to make spoken communication more accessible to Deaf and Hard-of-Hearing (DHH) individuals.

Beyond conventional speech-to-text transcription, VOVI investigates how paralinguistic and spatial information embedded in speech—including pitch, loudness, emphasis, pauses, emotion, and sound direction—can be translated into visual representations.

The system integrates speech processing, machine learning, digital signal processing, and embedded hardware into a multimodal wearable interface.

**Development Period:** 2026  
**Research Areas:** Affective Computing, Digital Signal Processing, Human-Computer Interaction, Embedded Systems

> VOVI 1.0 represents the initial stage of the VOVI research project. Its successor, [VOVI 2.0](https://github.com/mnjoo-real/VOVI-2.0), extends this work toward bidirectional sign language communication.

## Research Motivation

Conventional automatic captioning systems primarily communicate what is being said, rather than how it is being said.

Spoken communication contains additional information conveyed through acoustic and paralinguistic features:

- Pitch and intonation
- Loudness and emphasis
- Speaking rhythm and pauses
- Emotional expression
- Spatial direction of sound

These features can influence how an utterance is interpreted, yet are often unavailable through conventional text-based captions.

VOVI 1.0 explores how these different information channels can be represented through a wearable visual interface without relying exclusively on the literal content of speech.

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

The wearable prototype uses an ESP32-S3 microcontroller for audio acquisition, communication, and display control. Computationally intensive speech processing and machine learning inference are performed on a connected computer.

## Core Technologies

### 1. Speech-Style Visualization

VOVI converts acoustic characteristics of speech into visual caption attributes.

| Acoustic Feature | Visual Representation |
| --- | --- |
| Fundamental frequency | Text color in the browser interface |
| Loudness | Font weight |
| Syllable elongation | Extension markers |
| Emphasis | Emphasis markers |
| Pauses | Pause markers |
| Speech timing | Progressive caption presentation |

The implementation adapts the speech-style captioning approach proposed by Ahn et al. for live speech processing.

Unlike whole-recording approaches, the live system uses bounded session statistics without requiring future audio.

Korean syllable-level timing is obtained through CTC-based forced alignment, with a word-level fallback when reliable syllable alignment is unavailable.

![Speech Visualization Interface](voice-visualization/voice-visualization/data/validation/current_live_ui.png)

### 2. Speech Emotion Recognition

The speech emotion recognition pipeline combines a pretrained wav2vec2 encoder with a multilayer perceptron trained on Korean emotional speech data.

The model preserves annotator disagreement by learning probability distributions rather than treating every recording as having a single objectively correct emotion.

- Frozen wav2vec2 speech encoder
- 1,024-dimensional utterance embeddings
- 64-unit hidden-layer MLP classifier
- Seven emotion categories
- Soft-label cross-entropy optimization
- Temperature scaling
- Confidence-based prediction abstention

The experiments compare six training-data configurations and three input representations, resulting in 18 experimental conditions.

### 3. Uncertainty-Aware Emotion Visualization

Incorrect emotional interpretations may introduce misleading information into conversations.

VOVI therefore incorporates an abstention mechanism that suppresses emotion predictions when model confidence or the margin between competing classes is insufficient.

This approach explicitly evaluates the trade-off between prediction accuracy and display coverage.

Uncertain predictions are withheld rather than automatically presented as neutral emotions.

### 4. Sound Direction Estimation

A four-microphone wearable array estimates the coarse direction of incoming sound relative to the wearer.

The signal processing pipeline includes:

- Fourth-order Butterworth high-pass filtering
- Microphone-specific noise profiling
- Left-right acoustic energy comparison
- Center-offset calibration
- Threshold-based directional classification

The estimator distinguishes left, center, and right sound directions, with an additional unknown state for insufficient acoustic evidence.

### 5. Embedded Hardware Integration

The physical prototype integrates:

| Component | Function |
| --- | --- |
| ESP32-S3 | Embedded control and wireless communication |
| 4 × INMP441 MEMS microphones | Acoustic acquisition |
| 2 × 128 × 64 OLED displays | Visual information delivery |
| I2S interfaces | Digital microphone communication |
| I2C interfaces | Display communication |
| TCP communication | Computer-to-device data transfer |

The hardware and software communicate through a versioned binary protocol, allowing processed caption frames to be transmitted to the wearable displays.

![OLED Caption Preview](hwsw_integration/CPU/preview/oled1_caption.png)

## Experimental Results

### Speech Emotion Recognition

The emotion recognition experiments use 43,975 Korean speech recordings, including a held-out test set of 6,585 recordings.

| Metric | Result |
| --- | ---: |
| Overall accuracy on majority-label test samples | 70.06% |
| Unweighted average recall | 61.09% |
| Macro-F1 | 64.14% |
| Weighted-F1 | 69.35% |

### Selective Emotion Prediction

| Prediction Policy | Coverage | Conditional Accuracy |
| --- | ---: | ---: |
| Without abstention | 100% | 70.06% |
| Calibrated fixed-threshold policy | 33.5% | 91.13% |
| Calibrated development-selected policy | 74.1% | 78.69% |

Coverage is calculated across the full test set, while conditional accuracy is calculated on accepted recordings with majority-agreed labels.

![Emotion Recognition Calibration](voice-visualization/voice-visualization/fine%20tuning/results/ser-calibration-abstention-2026-10-21/D0_embedding/reliability.png)

### Sound Direction Estimation

| Microphone Configuration | Calibration Accuracy |
| --- | ---: |
| Four microphones, initial thresholds | 43.4% |
| Four microphones, fitted thresholds | 79.6% |
| Selected two-microphone pair | 84.2% |

These results were obtained from calibration recordings and should not be interpreted as independent real-world validation.

## Repository Structure

| Directory | Description |
| --- | --- |
| `voice-visualization/` | Speech visualization, acoustic analysis, SER experiments, and browser interface |
| `D0_embedding/` | Portable speech emotion recognition inference package |
| `hardware/` | Circuit design and hardware documentation |
| `hwsw_integration/CPU/` | ESP32 firmware and CPU inference integration |
| `hwsw_integration/MIC/` | Microphone experiments and direction estimation |
| `hwsw_integration/STT/` | Speech recognition engine experiments |
| `hwsw_integration/SER/` | Emotion recognition integration |
| `hwsw_integration/Ahn/` | Speech-style visualization engine |
| `hwsw_integration/0_RUN/` | Integrated prototype execution |
| `hwsw_integration/GPU/` | Experimental GPU integration plans |

## Installation and Reproducibility

Detailed implementation instructions, configuration files, experimental scripts, and evaluation results are provided throughout the repository.

- [Getting Started](hwsw_integration/GETTING_STARTED_KO.md)
- [CPU Integration](hwsw_integration/CPU/README.md)
- [Speech Visualization](voice-visualization/voice-visualization/README.md)
- [Emotion Recognition Model](D0_embedding/README_KO.md)
- [Microphone Experiments](hwsw_integration/MIC/README.md)
- [Integrated Prototype](hwsw_integration/0_RUN/README.md)
- [Hardware Documentation](hardware/README.md)

The original speech datasets are not redistributed in this repository.

## Limitations

VOVI 1.0 is an experimental research prototype.

- Speech emotion recognition was evaluated on a recording-level split rather than a verified speaker-independent split.
- Sound direction results are based on calibration recordings.
- The monochrome OLED displays cannot reproduce the full-color browser visualization.
- Computationally intensive CPU configurations do not consistently achieve real-time processing.
- Complete GPU integration remains experimental.
- Formal user studies evaluating comprehension and usability with DHH participants have not yet been conducted.

## Project Evolution

VOVI 1.0 established the foundation for representing speech through multiple visual and spatial information channels.

[VOVI 2.0](https://github.com/mnjoo-real/VOVI-2.0) expands this foundation into bidirectional multimodal sign language communication, incorporating computer vision, sign language recognition, animated signing avatars, and speaker-aware interaction.

## References

Ahn et al. (2025). Visualizing speech styles in captions for deaf and hard-of-hearing viewers. International Journal of Human-Computer Studies, 194, 103386.

https://doi.org/10.1016/j.ijhcs.2024.103386

## Contact

Minjoo Lee

- [GitHub](https://github.com/mnjoo-real)
- [Research and Engineering Portfolio](https://mnjoo-real-portfolio.vercel.app/)