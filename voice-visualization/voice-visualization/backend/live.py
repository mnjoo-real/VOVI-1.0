"""Bounded local streaming prototype; paper rules with causal session statistics.

Live payloads are separate from canonical offline Timeline v0.1. Models are loaded
once, from the local cache only. No recovery policy or offline artifact is changed.
"""
from collections import deque
from dataclasses import asdict, dataclass, replace
from pathlib import Path
import tempfile
import time

import numpy as np
import yaml

from backend.ahn_mapping import pitch_to_color, volume_to_font_weight
from backend.asr import STTConfig, normalize_result
from backend.audio_features import AudioFeatureConfig, extract_rms
from backend.continuous_pitch import PitchTrack, extract_continuous_pitch, aggregate_pitch
from backend.preprocess import build_timeline
from backend.syllable_alignment import AlignmentConfig, KoreanCTCProvider, align_timeline

ROOT = Path(__file__).resolve().parents[1]
RATE = 16000


@dataclass(frozen=True)
class LiveConfig:
    chunk_seconds: float = 0.5
    partial_interval_seconds: float = 1.5
    max_utterance_seconds: float = 8.0
    silence_seconds: float = 0.6
    silence_rms: float = 0.008
    history_units: int = 2000
    warmup_units: int = 20
    extension_quantile: float = 0.95
    emphasis_quantile: float = 0.90
    pause_quantile: float = 0.90
    syllable_alignment: bool = True
    stt_beam_size: int = 1
    cpu_threads: int = 4
    pitch_backend: str = 'yin'
    stt_model: str | None = None
    emotion_enabled: bool = False
    stt_device: str | None = None
    stt_compute_type: str | None = None
    alignment_device: str | None = None

    def __post_init__(self):
        if not 0.1 <= self.chunk_seconds <= 1 or not self.chunk_seconds <= self.partial_interval_seconds <= self.max_utterance_seconds <= 15:
            raise ValueError('Invalid live buffer/partial interval')
        if not 0 < self.silence_seconds <= 3 or not 0 <= self.silence_rms < 1:
            raise ValueError('Invalid live silence settings')
        if not 1 <= self.warmup_units <= self.history_units <= 10000:
            raise ValueError('Invalid live statistics capacity')
        if any(not 0 <= q <= 1 for q in (self.extension_quantile, self.emphasis_quantile, self.pause_quantile)):
            raise ValueError('Invalid detection quantiles')
        if type(self.stt_beam_size) is not int or not 1 <= self.stt_beam_size <= 5 or type(self.cpu_threads) is not int or not 1 <= self.cpu_threads <= 32:
            raise ValueError('Invalid live decoder beam/thread count')
        if self.pitch_backend not in ('yin', 'pyin'):
            raise ValueError('Live pitch backend must be yin or pyin')
        if self.stt_model is not None and (not isinstance(self.stt_model, str) or not self.stt_model):
            raise ValueError('Live STT model must be a name/path or null')
        if type(self.emotion_enabled) is not bool:
            raise ValueError('emotion_enabled must be boolean')
        if any(device is not None and device not in ('cpu','cuda','auto') for device in (self.stt_device,self.alignment_device)):
            raise ValueError('Live device overrides must be cpu, cuda, auto or null')
        if self.stt_compute_type is not None and self.stt_compute_type not in ('int8','float16','float32','int8_float16'):
            raise ValueError('Invalid live STT compute type')

    @classmethod
    def load(cls):
        return cls(**yaml.safe_load((ROOT/'config/live.yaml').read_text(encoding='utf-8')))


class Models:
    def __init__(self, config):
        from faster_whisper import WhisperModel
        self.stt = replace(STTConfig.load(ROOT/'config/stt.yaml'), beam_size=config.stt_beam_size)
        if config.stt_device:
            self.stt = replace(self.stt,device=config.stt_device)
        if config.stt_compute_type:
            self.stt = replace(self.stt,compute_type=config.stt_compute_type)
        if config.stt_model:
            candidate = ROOT/config.stt_model
            self.stt = replace(self.stt, model=str(candidate) if candidate.is_dir() else config.stt_model)
        self.model = WhisperModel(self.stt.model, device=self.stt.device,
                                  compute_type=self.stt.compute_type, local_files_only=True,
                                  cpu_threads=config.cpu_threads, num_workers=1)
        self.alignment_config = AlignmentConfig.load()
        if config.alignment_device:
            self.alignment_config = replace(self.alignment_config,device=config.alignment_device)
        self.provider = None
        self.alignment_error = None
        if config.syllable_alignment:
            try:
                self.provider = KoreanCTCProvider(self.alignment_config)
            except Exception as error:
                self.alignment_error = str(error)
        # Load/JIT the acoustic backend before the browser starts capture. Otherwise
        # a one-time import can exhaust the bounded queue during the first utterance.
        live_pitch(np.sin(np.arange(RATE, dtype=np.float32)*2*np.pi*160/RATE)*.1, config)
        self.emotion = None
        self.emotion_error = None

    def prepare_emotion(self, config=None):
        if self.emotion is None:
            from backend.emotion import load_emotion_provider
            try:
                self.emotion = load_emotion_provider(config)
                self.emotion_error = None
            except Exception as error:
                self.emotion_error = str(error)

    def transcribe(self, samples):
        segments, info = self.model.transcribe(samples, language=self.stt.language,
            beam_size=self.stt.beam_size, word_timestamps=True, vad_filter=False,
            condition_on_previous_text=False)
        return normalize_result(segments, info)

    def align(self, timeline, samples):
        if self.provider is None:
            return timeline, self.alignment_error or 'alignment_disabled'
        import soundfile as sf
        # align_timeline retains its canonical schema and conservative acceptance.
        with tempfile.TemporaryDirectory(prefix='vovi-live-') as folder:
            path = Path(folder)/'utterance.wav'
            sf.write(path, samples, RATE, subtype='FLOAT')
            aligned, _ = align_timeline(timeline, path, self.alignment_config, provider=self.provider)
        return aligned, None


def live_pitch(samples, config):
    """One bounded track, reused across intervals. YIN is a live speed adaptation.

    Frame RMS and normalized periodic autocorrelation reject silent/noisy frames;
    the periodicity cutoff is provisional, not calibrated perceptual confidence.
    pYIN remains selectable for comparison with the offline implementation.
    """
    feature_config = AudioFeatureConfig(mode='continuous', silence_rms=config.silence_rms)
    if config.pitch_backend == 'pyin':
        return extract_continuous_pitch(samples, RATE, feature_config)
    import librosa
    size, hop = feature_config.frame_size, feature_config.hop_size
    if len(samples) < size:
        empty = np.empty(0)
        return PitchTrack(empty, empty, empty, np.empty(0, dtype=bool), empty, {'backend':'live_yin'})
    f0 = librosa.yin(samples, sr=RATE, fmin=feature_config.fmin_hz,
                     fmax=feature_config.fmax_hz, frame_length=size, hop_length=hop, center=False)
    frames = np.lib.stride_tricks.sliding_window_view(samples, size)[::hop]
    rms = np.sqrt(np.mean(frames.astype(np.float64)**2, axis=1))
    confidence = np.zeros(len(f0))
    for index, (frame, pitch) in enumerate(zip(frames, f0)):
        lag = round(RATE/float(pitch))
        centered = frame.astype(np.float64)-float(np.mean(frame))
        left, right = centered[:-lag], centered[lag:]
        energy = np.linalg.norm(left)*np.linalg.norm(right)
        confidence[index] = max(0., min(1., float(np.dot(left, right)/energy))) if energy else 0.
    voiced = (rms > config.silence_rms) & (confidence >= .6) & np.isfinite(f0) & (f0 >= feature_config.fmin_hz) & (f0 <= feature_config.fmax_hz)
    return PitchTrack((np.arange(len(f0))*hop+size/2)/RATE, f0, confidence, voiced, rms,
                      {'backend':'live_yin', 'periodicity_cutoff':.6, 'scope':'utterance'})


class OnlineStyles:
    def __init__(self, config):
        self.config = config
        self.history = {key: deque(maxlen=config.history_units) for key in ('pitch', 'rms', 'duration', 'gap')}

    def map(self, words, samples, track):
        measurements = []
        fallback = 0
        for word in words:
            hangul = [u for u in word.get('units', []) if u['unit_type'] == 'hangul_syllable']
            good = bool(hangul) and all(u['alignment']['status'] == 'aligned' and
                word['start'] <= u['start'] < u['end'] <= word['end'] for u in hangul)
            # Stronger live containment/ordering guard; never invent syllable times.
            good = good and all(a['end'] <= b['start'] for a, b in zip(hangul, hangul[1:]))
            units = word.get('units', []) if good else [dict(text=word['text'], start=word['start'], end=word['end'])]
            word['granularity'] = 'syllable' if good else 'word_fallback'
            fallback += not good
            word['display_units'] = []
            for unit in units:
                timed = unit.get('start') is not None and unit.get('end') is not None and unit['end'] > unit['start']
                if timed:
                    start, end = unit['start'], unit['end']
                    rms = extract_rms(samples[round(start*RATE):round(end*RATE)])
                    pitch = aggregate_pitch(track, start, end).f0_hz
                    syllables = max(1, sum('\uac00' <= c <= '\ud7a3' for c in unit['text']))
                    duration = (end-start) if good else (end-start)/syllables
                else:
                    rms = pitch = duration = None
                item = dict(text=unit['text'], start=unit.get('start'), end=unit.get('end'),
                            rms=rms, pitch=pitch, duration=duration,
                            measurement='syllable' if good and timed else 'word_proxy' if timed else 'non_acoustic')
                word['display_units'].append(item)
                if timed:
                    measurements.append(item)
            if word['gap_before'] > 0:
                self.history['gap'].append(word['gap_before'])
        for item in measurements:
            for key in ('pitch', 'rms', 'duration'):
                value = item[key]
                if value is not None and np.isfinite(value):
                    self.history[key].append(value)
        def quantile(key, q):
            return float(np.quantile(self.history[key], q)) if self.history[key] else None
        low, median, high = (quantile('pitch', q) for q in (0, .5, 1))
        vlow, vhigh = (quantile('rms', q) for q in (0, 1))
        thresholds = dict(duration=quantile('duration', self.config.extension_quantile),
                          pitch=quantile('pitch', self.config.emphasis_quantile),
                          rms=quantile('rms', self.config.emphasis_quantile),
                          gap=quantile('gap', self.config.pause_quantile))
        warm = len(self.history['duration']) >= self.config.warmup_units
        for word in words:
            emphasis = False
            word['pause'] = bool(warm and thresholds['gap'] is not None and word['gap_before'] > thresholds['gap'])
            for unit in word['display_units']:
                pitch, rms, duration = unit['pitch'], unit['rms'], unit['duration']
                unit['color'] = pitch_to_color(pitch, low, median, high)
                unit['font_weight'] = volume_to_font_weight(rms, vlow, vhigh)
                unit['extension'] = bool(warm and duration is not None and thresholds['duration'] is not None
                    and duration > thresholds['duration'] and rms is not None and rms > self.config.silence_rms)
                emphasis |= bool(warm and pitch is not None and thresholds['pitch'] is not None
                    and pitch > thresholds['pitch'] and rms is not None and thresholds['rms'] is not None and rms > thresholds['rms'])
            word['emphasis'] = emphasis
        return dict(warmup=not warm, counts={k: len(v) for k,v in self.history.items()},
                    thresholds=thresholds, fallback_words=fallback, total_words=len(words),
                    policy='bounded session history including current finalized utterance; no future audio',
                    fallback_detection='word-duration-per-Hangul-syllable proxy; not syllable localization')


class LiveSession:
    def __init__(self, models, config):
        self.models, self.config = models, config
        self.styles = OnlineStyles(config)
        self.storage = np.empty(int(RATE*config.max_utterance_seconds)+320, dtype=np.float32)
        self.used = 0
        self.received = self.origin = self.sequence = self.revision = self.utterance = 0
        self.last_partial_samples = 0
        self.voiced = False
        self.quiet_samples = 0
        self.previous_word_end = None
        self.touched = time.monotonic()
        self.closed = False

    @property
    def buffer(self):
        return self.storage[:self.used]

    def feed(self, samples, sequence, final=False):
        samples = np.asarray(samples, dtype=np.float32)
        if self.closed or type(sequence) is not int or sequence != self.sequence:
            raise ValueError('Closed session or unexpected chunk sequence')
        if samples.ndim != 1 or len(samples) > RATE*self.config.chunk_seconds*2:
            raise ValueError('PCM shape or chunk length is invalid')
        if not np.all(np.isfinite(samples)):
            raise ValueError('PCM contains nonfinite samples')
        # WebAudio floating PCM can exceed +/-1 (including Chrome's test source).
        # Retain these samples without clipping, but reject absurd numeric payloads.
        if np.any(np.abs(samples) > 16):
            raise ValueError('PCM amplitude exceeds supported floating audio range')
        self.sequence += 1
        self.touched = time.monotonic()
        started = time.perf_counter()
        events = []
        # Evaluate silence on 20 ms frames, independent of network chunk boundaries.
        for offset in range(0, len(samples), 320):
            block = samples[offset:offset+320]
            if not self.voiced and extract_rms(block) <= self.config.silence_rms:
                self.received += len(block)
                self.origin = self.received
                continue
            self.storage[self.used:self.used+len(block)] = block
            self.used += len(block)
            self.received += len(block)
            if extract_rms(block) > self.config.silence_rms:
                self.voiced = True
                self.quiet_samples = 0
            else:
                self.quiet_samples += len(block)
            if self.quiet_samples >= RATE*self.config.silence_seconds or len(self.buffer) >= RATE*self.config.max_utterance_seconds:
                events.append(self.decode(True))
                self.reset_buffer()
        if final:
            if len(self.buffer):
                events.append(self.decode(True))
                self.reset_buffer()
            self.closed = True
        elif len(self.buffer)-self.last_partial_samples >= RATE*self.config.partial_interval_seconds:
            events.append(self.decode(False))
            self.last_partial_samples = len(self.buffer)
        elapsed = time.perf_counter()-started
        return dict(sequence=sequence, next_sequence=self.sequence, events=events, closed=self.closed,
                    received_seconds=self.received/RATE, buffered_seconds=len(self.buffer)/RATE,
                    metrics=dict(processing_ms=round(elapsed*1000, 2),
                                 realtime_factor=elapsed/(len(samples)/RATE) if len(samples) else None))

    def reset_buffer(self):
        self.used = 0
        self.origin = self.received
        self.last_partial_samples = self.quiet_samples = 0
        self.voiced = False
        self.utterance += 1
        self.revision = 0

    def decode(self, final):
        began = time.perf_counter()
        result = self.models.transcribe(self.buffer)
        # Array decoding reports input duration; use sample count as authoritative clock.
        result.duration = len(self.buffer)/RATE
        timeline = asdict(build_timeline(result, 'live', self.models.stt, 'live'))
        self.revision += 1
        event = dict(id=f'utterance_{self.utterance}', revision=self.revision, final=final,
                     start=self.origin/RATE, end=self.received/RATE,
                     text=' '.join(s['text'] for s in timeline['segments']))
        words = [w for s in timeline['segments'] for w in s['words']]
        warnings = list(timeline['metadata']['warnings'])
        if final and words:
            asr_done = time.perf_counter()
            try:
                timeline, error = self.models.align(timeline, self.buffer)
                if error:
                    warnings.append('Syllable alignment unavailable: '+error)
            except Exception as error:
                warnings.append('Syllable alignment failed: '+str(error))
            aligned_done = time.perf_counter()
            words = [w for s in timeline['segments'] for w in s['words']]
            for segment in timeline['segments'][1:]:
                if segment['words']:
                    segment['words'][0]['separator'] = ' '
            previous = self.previous_word_end
            for word in words:
                absolute_start = self.origin/RATE + word['start']
                word['gap_before'] = max(0, absolute_start-previous) if previous is not None else 0
                previous = self.origin/RATE + word['end']
            # One utterance-wide F0 track, reused for all word/syllable intervals.
            track = live_pitch(self.buffer, self.config)
            event['statistics'] = self.styles.map(words, self.buffer, track)
            self.previous_word_end = previous
            event['metrics'] = dict(asr_ms=(asr_done-began)*1000,
                alignment_ms=(aligned_done-asr_done)*1000, acoustic_mapping_ms=(time.perf_counter()-aligned_done)*1000)
            event['pitch_backend'] = self.config.pitch_backend
            if self.config.emotion_enabled:
                from backend.emotion import unavailable
                emotion_start = time.perf_counter()
                provider = getattr(self.models, 'emotion', None)
                try:
                    event['emotion'] = provider.analyze(self.buffer, event['text']) if provider else unavailable(getattr(self.models,'emotion_error',None) or 'model_not_prepared')
                except Exception as error:
                    event['emotion'] = unavailable('inference_error: '+str(error))
                event['metrics']['emotion_ms'] = (time.perf_counter()-emotion_start)*1000
        # Convert local model coordinates once to the session sample clock.
        for word in words:
            word['id'] = f"{event['id']}_{word['id']}"
            for unit in word.get('display_units', []):
                for key in ('start', 'end'):
                    if unit.get(key) is not None:
                        unit[key] += self.origin/RATE
            word['start'] += self.origin/RATE
            word['end'] += self.origin/RATE
            word.pop('units', None)
        event.update(words=words, warnings=warnings, processing_ms=(time.perf_counter()-began)*1000)
        return event
