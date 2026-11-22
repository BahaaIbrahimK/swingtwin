"""Replica of the firmware's 2-pole low-pass filter (``src/utils/src/filter.c``, lpf2p*).

A second-order Butterworth biquad (bilinear transform with pre-warping). The firmware uses it at
1 kHz for the accelerometer (30 Hz) and gyroscope (80 Hz) before logging and before the
controller, and optionally on PID derivative terms.
"""

from __future__ import annotations

import math


class Lpf2p:
    def __init__(self, sample_freq: float, cutoff_freq: float):
        if cutoff_freq <= 0.0:
            raise ValueError("cutoff must be positive")  # firmware: lpf2pInit returns early
        fr = sample_freq / cutoff_freq
        ohm = math.tan(math.pi / fr)
        c = 1.0 + 2.0 * math.cos(math.pi / 4.0) * ohm + ohm * ohm
        self.b0 = ohm * ohm / c
        self.b1 = 2.0 * self.b0
        self.b2 = self.b0
        self.a1 = 2.0 * (ohm * ohm - 1.0) / c
        self.a2 = (1.0 - 2.0 * math.cos(math.pi / 4.0) * ohm + ohm * ohm) / c
        self.d1 = 0.0
        self.d2 = 0.0

    def apply(self, sample: float) -> float:
        d0 = sample - self.d1 * self.a1 - self.d2 * self.a2
        if not math.isfinite(d0):  # firmware: don't let bad values propagate
            d0 = sample
        out = d0 * self.b0 + self.d1 * self.b1 + self.d2 * self.b2
        self.d2 = self.d1
        self.d1 = d0
        return out

    def reset(self, sample: float) -> float:
        """Settle the filter at a constant input (firmware lpf2pReset)."""
        dval = sample / (self.b0 + self.b1 + self.b2)
        self.d1 = dval
        self.d2 = dval
        return self.apply(sample)


class Lpf2pVec:
    """Three independent Lpf2p channels (one per axis), as the IMU driver uses."""

    def __init__(self, sample_freq: float, cutoff_freq: float):
        self.ch = [Lpf2p(sample_freq, cutoff_freq) for _ in range(3)]

    def apply(self, v):
        return [f.apply(float(x)) for f, x in zip(self.ch, v)]

    def reset(self, v):
        return [f.reset(float(x)) for f, x in zip(self.ch, v)]
