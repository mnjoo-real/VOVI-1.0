"""Streaming high-pass filter for the energy direction estimator (no SciPy dependency)."""
from __future__ import annotations

import math

import numpy as np


class StreamingHighPass:
    """Causal 4th-order Butterworth high-pass: two biquads (RBJ cookbook) with state kept across packets."""

    Q = (0.54119610, 1.30656296)

    def __init__(self, cutoff_hz: float, rate: int = 16000):
        if not 0 < cutoff_hz < rate / 2:
            raise ValueError("cutoff must be between 0 and Nyquist")
        w0 = 2 * math.pi * cutoff_hz / rate
        cos, sin = math.cos(w0), math.sin(w0)
        self.sections = []
        for q in self.Q:
            alpha = sin / (2 * q)
            a0 = 1 + alpha
            self.sections.append(((1 + cos) / 2 / a0, -(1 + cos) / a0, (1 + cos) / 2 / a0,
                                  -2 * cos / a0, (1 - alpha) / a0))
        self.state = [[0.0, 0.0, 0.0, 0.0] for _ in self.sections]  # x1, x2, y1, y2

    def process(self, samples: np.ndarray) -> np.ndarray:
        data = samples.astype(np.float64).tolist()
        for (b0, b1, b2, a1, a2), st in zip(self.sections, self.state):
            x1, x2, y1, y2 = st
            out = []
            append = out.append
            for x in data:
                y = b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
                x2, x1, y2, y1 = x1, x, y1, y
                append(y)
            st[:] = [x1, x2, y1, y2]
            data = out
        return np.asarray(data, dtype=np.float32)
