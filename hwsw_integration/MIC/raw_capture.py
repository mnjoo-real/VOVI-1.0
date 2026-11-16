"""Retain transmitted PCM16 in bounded memory; export after capture stops."""
import csv
from pathlib import Path
import wave

import numpy as np

SAMPLE_RATE = 16000


class RawCapture:
    def __init__(self, warmup, seconds, max_bytes=128 * 1024 * 1024):
        self.warmup_frames = int(warmup * SAMPLE_RATE)
        self.total_frames = int((warmup + seconds) * SAMPLE_RATE)
        self.max_bytes = max_bytes
        self.bytes_stored = 0
        self.starts = [None, None]
        self.counts = [0, 0]
        self.buffers = [[], []]
        self.gaps = [[], []]  # (first_frame, frames) zero-filled because the device dropped audio

    def _append(self, group, data):
        if self.bytes_stored + len(data) > self.max_bytes:
            raise ValueError("Raw PCM memory limit exceeded; trial stopped without dropping samples")
        if data:
            self.buffers[group].append(data)
            self.counts[group] += len(data) // 4
            self.bytes_stored += len(data)

    def add(self, group, first, payload):
        if group not in (0, 1) or len(payload) % 4:
            raise ValueError("Invalid raw stereo PCM packet")
        if self.starts[group] is None:
            self.starts[group] = first
        expected = self.starts[group] + self.counts[group]
        if self.counts[group] == self.total_frames:
            return  # target reached; later packets from the faster bus need not be saved
        if first < expected:
            raise ValueError("Overlapping raw PCM; refusing to splice")
        if first > expected:
            # Keep the time axis: fill the dropped span with silence and remember where it is.
            frames = min(first - expected, self.total_frames - self.counts[group])
            self.gaps[group].append((self.counts[group], frames))
            self._append(group, bytes(frames * 4))
        count = min(len(payload) // 4, self.total_frames - self.counts[group])
        self._append(group, payload[:count * 4])

    def export(self, directory):
        directory = Path(directory)
        files = []
        for group in (0, 1):
            stereo = np.frombuffer(b"".join(self.buffers[group]), dtype="<i2").reshape(-1, 2)
            in_gap = np.zeros(len(stereo), bool)
            for start, frames in self.gaps[group]:
                in_gap[start:start + frames] = True
            for channel in (0, 1):
                mic = group * 2 + channel + 1
                samples = stereo[:, channel]
                csv_name, wav_name = f"MIC{mic}_raw.csv", f"MIC{mic}.wav"
                with (directory / csv_name).open("w", newline="", encoding="utf-8-sig") as handle:
                    writer = csv.writer(handle)
                    writer.writerow(["sample_index", "time_s", "pcm16", "normalized", "phase"])
                    start = self.starts[group] or 0
                    writer.writerows((start + i, f"{i / SAMPLE_RATE:.6f}", int(value),
                                      f"{int(value) / 32768:.8f}",
                                      "gap" if in_gap[i] else "warmup" if i < self.warmup_frames else "measurement")
                                     for i, value in enumerate(samples))
                with wave.open(str(directory / wav_name), "wb") as audio:
                    audio.setnchannels(1)
                    audio.setsampwidth(2)
                    audio.setframerate(SAMPLE_RATE)
                    # WAV playback excludes the preparation interval; gaps are silence.
                    audio.writeframes(samples[self.warmup_frames:].astype("<i2").tobytes())
                files.extend((csv_name, wav_name))
        return {"raw_files": files, "raw_samples_per_mic": [self.counts[0]] * 2 + [self.counts[1]] * 2,
                "raw_group_start_indices": self.starts,
                "raw_capture_complete": all(n == self.total_frames for n in self.counts),
                "raw_gap_frames": [sum(f for _, f in g) for g in self.gaps],
                "raw_format": "ESP32 transmitted PCM16 before PC gain/noise calibration; not I2S signed32",
                "raw_time_reference": "time_s starts at each bus's first packet; buses are not sample synchronized",
                "raw_gap_fill": "audio dropped by the device is zero-filled and marked phase=gap",
                "wav_warmup_excluded": True}
