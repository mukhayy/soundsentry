"""
direction_detector.py
---------------------
Estimates sound direction using two physics-based methods:

  1. ITD (Interaural Time Difference)
     GCC-PHAT cross-correlation between left/right mic channels.
     Positive delay = left channel leads = sound from LEFT.

  2. ILD (Interaural Level Difference)
     RMS energy comparison between channels.
     Left louder = sound from LEFT.

Combined into a confidence-weighted DirectionResult.

Physical constants:
  Speed of sound : 343 m/s at 20C
  Ear separation : 0.215 m (adult average)
  Max ITD        : ~0.627 ms

Runs in under 1ms. No ML required.
"""

from dataclasses import dataclass
from typing import Literal, Optional
import numpy as np
from soundsentry.audio_capture import AudioChunk

Direction = Literal["left", "right", "front", "rear", "unknown"]

SPEED_OF_SOUND_MPS = 343.0
EAR_SEPARATION_M   = 0.215
MAX_ITD_MS = (EAR_SEPARATION_M / SPEED_OF_SOUND_MPS) * 1000.0  # ~0.627 ms

ITD_SIDE_THRESHOLD_MS = 0.05
ILD_SIDE_THRESHOLD_DB = 1.5
ILD_STRONG_DB         = 6.0
MIN_ENERGY            = 1e-8


@dataclass
class DirectionResult:
    direction: Direction
    confidence: float
    itd_ms: float
    ild_db: float
    azimuth_deg: Optional[float]

    def to_str(self) -> str:
        arrows = {"left": "LEFT", "right": "RIGHT",
                  "front": "FRONT", "rear": "REAR", "unknown": "UNKNOWN"}
        return "{} (confidence {:.0%})".format(arrows[self.direction], self.confidence)


class DirectionDetector:
    """
    Estimates which direction a sound is coming from using ITD + ILD.

    Usage:
        detector = DirectionDetector(sample_rate=44100)
        result   = detector.detect(chunk)
        print(result.to_str())   # e.g. "LEFT (confidence 82%)"
    """

    def __init__(self, sample_rate=44100):
        self.sample_rate = sample_rate

    def detect(self, chunk: AudioChunk) -> DirectionResult:
        left  = chunk.left.astype(np.float64)
        right = chunk.right.astype(np.float64)

        if self._is_silent(left) and self._is_silent(right):
            return DirectionResult("unknown", 0.0, 0.0, 0.0, None)

        itd_ms  = self._compute_itd(left, right)
        ild_db  = self._compute_ild(left, right)
        azimuth = self._itd_to_azimuth(itd_ms)
        direction, confidence = self._classify(itd_ms, ild_db)

        return DirectionResult(direction, confidence, itd_ms, ild_db, azimuth)

    def _compute_itd(self, left, right):
        """GCC-PHAT cross-correlation. Returns delay in ms (positive = left leads)."""
        n_corr = len(left) + len(right) - 1
        n_fft  = 1 << (n_corr - 1).bit_length()

        L = np.fft.rfft(left,  n=n_fft)
        R = np.fft.rfft(right, n=n_fft)

        # R*conj(L): right-delayed-by-d → spike at +d (positive = left leads = sound from left).
        # L*conj(R) gives the conjugate, placing the spike at n_fft-d instead.
        cross = R * np.conj(L)
        mag   = np.abs(cross)
        mag[mag < 1e-10] = 1e-10
        corr  = np.fft.irfft(cross / mag, n=n_fft)

        # fftshift on the FULL n_fft array before any truncation.
        # The old code did corr[:n_corr] first, which silently dropped the spike when
        # it landed at n_fft-d (negative-lag cases) because n_fft-d > n_corr.
        corr    = np.fft.fftshift(corr)
        centre  = n_fft // 2
        max_lag = int(MAX_ITD_MS * self.sample_rate / 1000.0)
        window  = corr[centre - max_lag : centre + max_lag + 1]
        lag     = int(np.argmax(window)) - max_lag

        return (lag / self.sample_rate) * 1000.0

    def _itd_to_azimuth(self, itd_ms):
        ratio = max(-1.0, min(1.0, itd_ms / MAX_ITD_MS))
        try:
            return float(np.degrees(np.arcsin(ratio)))
        except Exception:
            return None

    def _compute_ild(self, left, right):
        rms_l = max(float(np.sqrt(np.mean(left  ** 2))), 1e-10)
        rms_r = max(float(np.sqrt(np.mean(right ** 2))), 1e-10)
        return float(20.0 * np.log10(rms_l / rms_r))

    def _classify(self, itd_ms, ild_db):
        itd_abs = abs(itd_ms)
        ild_abs = abs(ild_db)

        itd_side = ("left" if itd_ms > 0 else "right") if itd_abs >= ITD_SIDE_THRESHOLD_MS else None
        ild_side = ("left" if ild_db > 0 else "right") if ild_abs >= ILD_SIDE_THRESHOLD_DB else None

        if itd_side and ild_side:
            direction  = itd_side
            agreement  = itd_side == ild_side
            confidence = self._conf(itd_abs, ild_abs, agreement)
            if not agreement:
                confidence *= 0.6
        elif itd_side:
            direction  = itd_side
            confidence = self._conf(itd_abs, 0.0, False) * 0.75
        elif ild_side:
            direction  = ild_side
            confidence = self._conf(0.0, ild_abs, False) * 0.60
        else:
            direction  = "front"   # Safer default than rear
            confidence = 0.3

        return direction, round(min(1.0, confidence), 2)

    def _conf(self, itd_abs, ild_abs, agreement):
        itd_c = min(1.0, itd_abs / (MAX_ITD_MS * 0.7)) if itd_abs > 0 else 0.0
        ild_c = min(1.0, ild_abs / ILD_STRONG_DB)       if ild_abs > 0 else 0.0
        score = 0.65 * itd_c + 0.35 * ild_c
        return min(1.0, score * 1.2) if agreement else score

    def _is_silent(self, ch):
        return float(np.mean(ch ** 2)) < MIN_ENERGY
