"""
prefilter.py
------------
Fast heuristic filter — runs before Gemma 4.
Purpose: keep 95%+ of quiet/safe audio away from the model entirely.
         Only suspicious sounds pass through to classification.

This is critical for battery life and latency.
The pre-filter runs in <1ms. Gemma takes ~200-500ms.

Rules (tunable via config):
  - Sound must be above minimum loudness threshold
  - Sound must have characteristics of danger sounds (freq range, patterns)
  - Simple sliding window to avoid spamming Gemma on the same sound
"""

import time
from dataclasses import dataclass

from soundsentry.audio_features import AudioFeatures


# ── Config ─────────────────────────────────────────────────────────────────────

@dataclass
class PrefilterConfig:
    min_rms_db: float = -28.0           # Minimum loudness to consider
    min_dominant_freq_hz: float = 200.0 # Ignore very low rumble
    max_dominant_freq_hz: float = 8000.0 # Ignore ultrasonic
    min_mid_high_energy: float = 0.3    # Danger sounds dominate mid/high bands
    max_spectral_flatness: float = 0.5  # Horns/sirens are tonal (<0.5); crowd/rain is noisy (>0.5)
    max_centroid_dominant_ratio: float = 2.0  # Tonal sounds: centroid ≈ dominant (ratio ~1). Broadband: ratio >> 1
    cooldown_seconds: float = 3.0       # Don't re-classify same sound repeatedly
    min_onset_strength: float = 0.1     # Some attack is expected


DEFAULT_CONFIG = PrefilterConfig()


# ── Pre-filter ─────────────────────────────────────────────────────────────────

class PreFilter:
    """
    Lightweight rule-based filter.
    Returns True if the audio chunk should be sent to Gemma.
    """

    def __init__(self, config: PrefilterConfig = DEFAULT_CONFIG):
        self.config = config
        self._last_classify_time: float = 0.0

    def should_classify(self, features: AudioFeatures) -> tuple[bool, str]:
        """
        Returns (should_classify: bool, reason: str).
        Reason is logged for debugging.
        """
        cfg = self.config

        # Rule 1: Is it loud enough?
        if not features.is_loud_enough(cfg.min_rms_db):
            return False, f"too quiet ({features.rms_db:.1f} dB)"

        # Rule 2: Is the frequency in a relevant range?
        if features.dominant_freq_hz < cfg.min_dominant_freq_hz:
            return False, f"too low frequency ({features.dominant_freq_hz:.0f} Hz)"
        if features.dominant_freq_hz > cfg.max_dominant_freq_hz:
            return False, f"too high frequency ({features.dominant_freq_hz:.0f} Hz)"

        # Rule 3: Does it have mid/high frequency energy? (sirens, horns do)
        mid_high_energy = features.energy_mid + features.energy_high
        if mid_high_energy < cfg.min_mid_high_energy:
            return False, f"insufficient mid/high energy ({mid_high_energy:.2f})"

        # Rule 4: Is it tonal? Horns and sirens are pure tones (flatness < 0.5).
        # Crowd noise, rain, wind, traffic rumble are broadband (flatness > 0.5).
        # This is a hard physical property — no LLM needed to decide this.
        if features.spectral_flatness > cfg.max_spectral_flatness:
            return False, f"broadband noise, not a tonal danger sound (flatness={features.spectral_flatness:.2f})"

        # Rule 5: Centroid-to-dominant ratio.
        # Tonal sounds (horn, siren): energy concentrated near dominant freq → ratio ~1.0–1.5
        # Broadband sounds (crowd, music, traffic): energy spread high → ratio >> 2.0
        # This catches crowd noise that has tonal elements (e.g. voices) but still broad spectrum.
        if features.dominant_freq_hz > 0:
            ratio = features.spectral_centroid_hz / features.dominant_freq_hz
            if ratio > cfg.max_centroid_dominant_ratio:
                return False, f"broadband spectrum (centroid/dominant ratio={ratio:.1f})"

        # Rule 7: Cooldown — don't spam Gemma on the same ongoing sound
        now = time.monotonic()
        if (now - self._last_classify_time) < cfg.cooldown_seconds:
            return False, "cooldown active"

        # Passed all filters
        self._last_classify_time = now
        return True, "passed pre-filter"

    def reset_cooldown(self) -> None:
        """Call this when a new distinct sound event is detected."""
        self._last_classify_time = 0.0

    def extend_cooldown(self) -> None:
        """Call this after classification completes to restart the cooldown window.
        Prevents repeated alerts when Gemma inference takes longer than the cooldown."""
        self._last_classify_time = time.monotonic()
