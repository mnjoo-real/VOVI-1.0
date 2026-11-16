"""Experimental energy-weighted four-microphone input for one STT session.

The two stereo buses have independent clocks. Pair FIFO audio relative to each
bus's first received sample, retaining a jitter reserve and gently resampling
bus 1 to follow bus 0. This compensates slow clock drift, not acoustic delay,
initial capture offset, phase, or multiple simultaneous speakers.
"""
from __future__ import annotations

import numpy as np

from .protocol import SAMPLE_RATE


class WeightedMicMixer:
    block_size = 320  # 20 ms at 16 kHz
    reserve = 1024   # about 64 ms of buffering on both buses
    max_buffer = SAMPLE_RATE  # fail on a stalled bus instead of dropping audio

    def __init__(self, gains=(1., 1., 1., 1.), noise_powers=(0., 0., 0., 0.),
                 floor=0.008):
        self.gains = np.asarray(gains, dtype=np.float32)
        self.noise = np.asarray(noise_powers, dtype=np.float64)
        if (self.gains.shape != (4,) or self.noise.shape != (4,)
                or not np.all(np.isfinite(self.gains)) or np.any(self.gains < 0)
                or not np.any(self.gains > 0)
                or not np.all(np.isfinite(self.noise)) or np.any(self.noise < 0)
                or not np.isfinite(floor) or floor < 0):
            raise ValueError("mix gains/noise must be four finite nonnegative values; gains cannot all be zero")
        self.floor_power = floor * floor
        self.buffers = [np.empty((0, 2), dtype=np.float32) for _ in range(2)]
        self.weights = np.full(4, .25, dtype=np.float64)
        self.powers = np.zeros(4, dtype=np.float64)
        self.rate_adjustment = 0.0
        self.phase = 0.0

    def feed(self, group: int, stereo: np.ndarray) -> list[np.ndarray]:
        if group not in (0, 1) or stereo.ndim != 2 or stereo.shape[1] != 2:
            raise ValueError("expected a stereo packet from group 0 or 1")
        samples = stereo.astype(np.float32) / 32768.0
        self.buffers[group] = np.concatenate((self.buffers[group], samples))
        if len(self.buffers[group]) > self.max_buffer:
            raise ValueError("weighted mix buffer overflow: one I2S bus stalled or clocks diverged")

        output = []
        n = self.block_size
        while min(map(len, self.buffers)) >= n + self.reserve:
            # Low-pass the FIFO occupancy difference. Limit correction to 0.5%
            # so network packet timing cannot cause sudden pitch/time changes.
            error = len(self.buffers[1]) - len(self.buffers[0])
            target_rate = float(np.clip(error / (SAMPLE_RATE * 5), -.005, .005))
            self.rate_adjustment += .01 * (target_rate - self.rate_adjustment)
            step = 1.0 + self.rate_adjustment
            positions = self.phase + np.arange(n) * step
            indexes = positions.astype(np.int64)
            fraction = (positions - indexes).astype(np.float32)[:, None]
            secondary = self.buffers[1]
            right = secondary[indexes] * (1 - fraction) + secondary[indexes + 1] * fraction
            end = self.phase + n * step
            consumed = int(end)
            self.phase = end - consumed
            channels = np.column_stack((self.buffers[0][:n], right)) * self.gains
            self.buffers[0] = self.buffers[0][n:]
            self.buffers[1] = self.buffers[1][consumed:]

            power = np.mean(channels.astype(np.float64) ** 2, axis=0)
            self.powers += .2 * (power - self.powers)
            scores = np.maximum(self.powers - self.noise, 0)
            target_weights = self.weights.copy()
            if float(np.max(scores)) >= self.floor_power and float(np.sum(scores)) > 0:
                target_weights = scores / np.sum(scores)
            next_weights = self.weights + .2 * (target_weights - self.weights)
            # Crossfade gains over the block to avoid a discontinuous switch.
            ramp = np.linspace(0, 1, n)[:, None]
            weights = self.weights + ramp * (next_weights - self.weights)
            mono = np.sum(channels * weights, axis=1)
            output.append(np.clip(mono, -1, 1).astype(np.float32))
            self.weights = next_weights
        return output
