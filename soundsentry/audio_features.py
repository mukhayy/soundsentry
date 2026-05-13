"""
audio_features.py
-----------------
Extracts acoustic features from raw audio chunks.
These features are passed as a human-readable description to Gemma 4,
so it can reason about the sound without needing raw audio input.

Features extracted:
  - RMS energy (loudness)
  - Dominant frequency (pitch)
  - Spectral centroid (brightness)
  - Zero crossing rate (roughness / noise-like quality)
  - Frequency band energies (low / mid / high)
  - Onset strength (sudden sound events)
  - Basic pattern (rising / falling / steady pitch)
"""

from dataclasses import dataclass

import librosa
import numpy as np

from soundsentry.audio_capture import AudioChunk


# ── Feature dataclass ──────────────────────────────────────────────────────────

@dataclass
class AudioFeatures:
    """Structured acoustic features extracted from one audio chunk."""

    # Energy
    rms_db: float                   # Loudness in dB
    peak_db: float                  # Peak amplitude in dB

    # Frequency
    dominant_freq_hz: float         # Most prominent frequency
    spectral_centroid_hz: float     # "Brightness" of the sound
    zero_crossing_rate: float       # High = noisy/consonant, Low = tonal

    # Band energies (normalised 0–1)
    energy_low: float               # 20–300 Hz (rumble, bass)
    energy_mid: float               # 300–3000 Hz (voice, horns)
    energy_high: float              # 3000–20000 Hz (hiss, sirens)

    # Tonality
    spectral_flatness: float        # 0.0 = pure tone, 1.0 = pure noise (key crowd vs horn signal)

    # Dynamics
    onset_strength: float           # Suddenness of the sound (0–1)
    pitch_trend: str                # "rising" | "falling" | "steady" | "unknown"
    pitch_range_hz: float           # Max - min dominant freq across segments
    freq_profile: list              # Dominant freq per segment — reveals siren sweep pattern

    # Raw for reference
    duration_ms: float

    def is_loud_enough(self, threshold_db: float = -40.0) -> bool:
        """True if the chunk has enough energy to be worth classifying."""
        return self.rms_db > threshold_db

    def to_description(self) -> str:
        """
        Convert features to a structured numeric report for Gemma.
        Provides raw measurements — Gemma draws its own conclusions.
        """
        profile_str = " → ".join(f"{f}Hz" for f in self.freq_profile) if self.freq_profile else "n/a"
        return (
            f"Duration: {self.duration_ms:.0f}ms | "
            f"Level: {self.rms_db:.1f}dB RMS | "
            f"Dominant frequency: {self.dominant_freq_hz:.0f}Hz | "
            f"Spectral centroid: {self.spectral_centroid_hz:.0f}Hz | "
            f"Spectral flatness: {self.spectral_flatness:.3f} (0=pure tone, 1=pure noise) | "
            f"Zero crossing rate: {self.zero_crossing_rate:.3f} | "
            f"Band energy — low(20-300Hz): {self.energy_low:.2f}, mid(300-3kHz): {self.energy_mid:.2f}, high(3k+Hz): {self.energy_high:.2f} | "
            f"Pitch trend: {self.pitch_trend}, sweep range: {self.pitch_range_hz:.0f}Hz | "
            f"Frequency per segment: {profile_str} | "
            f"Onset sharpness: {self.onset_strength:.2f} (0=gradual, 1=sudden)"
        )


# ── Extractor ──────────────────────────────────────────────────────────────────

def extract_features(chunk: AudioChunk) -> AudioFeatures:
    """
    Extract all acoustic features from a raw AudioChunk.
    Returns an AudioFeatures dataclass.
    """
    y = chunk.mono.astype(np.float32)
    sr = chunk.sample_rate

    # ── Energy ─────────────────────────────────────────────────────────────────
    rms = float(np.sqrt(np.mean(y ** 2)))
    rms_db = float(librosa.amplitude_to_db(np.array([rms]), ref=1.0)[0])
    peak = float(np.max(np.abs(y)))
    peak_db = float(librosa.amplitude_to_db(np.array([peak]), ref=1.0)[0])

    # ── Frequency ──────────────────────────────────────────────────────────────
    # FFT for dominant frequency
    fft = np.abs(np.fft.rfft(y))
    freqs = np.fft.rfftfreq(len(y), d=1.0 / sr)
    dominant_freq = float(freqs[np.argmax(fft)])

    # Spectral centroid
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    spectral_centroid = float(np.mean(centroid))

    # Zero crossing rate
    zcr = librosa.feature.zero_crossing_rate(y)
    zero_crossing = float(np.mean(zcr))

    # Spectral flatness (geometric mean / arithmetic mean of power spectrum)
    # 0.0 = perfectly tonal (horn/siren), 1.0 = perfectly noisy (crowd/rain)
    flatness = librosa.feature.spectral_flatness(y=y)
    spectral_flatness = float(np.mean(flatness))

    # ── Band energies ──────────────────────────────────────────────────────────
    total_energy = np.sum(fft ** 2) + 1e-10

    def band_energy(low_hz: float, high_hz: float) -> float:
        mask = (freqs >= low_hz) & (freqs < high_hz)
        return float(np.sum(fft[mask] ** 2) / total_energy)

    energy_low = band_energy(20, 300)
    energy_mid = band_energy(300, 3000)
    energy_high = band_energy(3000, 20000)

    # ── Pitch trend and range ──────────────────────────────────────────────────
    pitch_trend, pitch_range_hz, freq_profile = _estimate_pitch_trend(y, sr)

    # ── Onset strength ─────────────────────────────────────────────────────────
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    onset_strength = float(np.max(onset_env) / (np.mean(onset_env) + 1e-6))
    onset_strength = min(1.0, onset_strength / 10.0)  # Normalise to 0–1

    return AudioFeatures(
        rms_db=rms_db,
        peak_db=peak_db,
        dominant_freq_hz=dominant_freq,
        spectral_centroid_hz=spectral_centroid,
        zero_crossing_rate=zero_crossing,
        energy_low=energy_low,
        energy_mid=energy_mid,
        energy_high=energy_high,
        spectral_flatness=spectral_flatness,
        onset_strength=onset_strength,
        pitch_trend=pitch_trend,
        pitch_range_hz=pitch_range_hz,
        freq_profile=freq_profile,
        duration_ms=chunk.duration_ms,
    )


def _estimate_pitch_trend(y: np.ndarray, sr: int):
    """
    Estimate pitch trend and frequency sweep range over the chunk.
    Splits into 6 segments for finer resolution (useful for siren detection).
    Returns (trend: str, pitch_range_hz: float).
    """
    if len(y) < 6:
        return "unknown", 0.0

    n_segments = 6
    seg_len = len(y) // n_segments
    pitches = []

    # Compute overall RMS for the whole chunk to set a silence threshold
    overall_rms = float(np.sqrt(np.mean(y ** 2))) if len(y) > 0 else 1e-9
    silence_threshold = overall_rms * 0.15  # Segment must have at least 15% of overall RMS

    for i in range(n_segments):
        seg = y[i * seg_len:(i + 1) * seg_len]
        if len(seg) == 0:
            continue
        seg_rms = float(np.sqrt(np.mean(seg ** 2)))
        if seg_rms < silence_threshold:
            # Segment is silent — mark as 0 so it doesn't fake an oscillation pattern
            pitches.append(0)
            continue
        fft = np.abs(np.fft.rfft(seg))
        freqs = np.fft.rfftfreq(len(seg), d=1.0 / sr)
        # Only consider frequencies above 80 Hz (ignore DC / low rumble)
        mask = freqs > 80
        if not np.any(mask):
            pitches.append(0)
            continue
        dominant = float(freqs[mask][np.argmax(fft[mask])])
        pitches.append(dominant)

    if len(pitches) < 2:
        return "unknown", 0.0, []

    # Only use voiced (non-silent) segments for trend and range calculation
    voiced = [p for p in pitches if p > 0]
    if len(voiced) < 2:
        return "unknown", 0.0, pitches

    pitch_range = float(max(voiced) - min(voiced))
    delta = voiced[-1] - voiced[0]
    threshold = 80  # Hz

    if delta > threshold:
        trend = "rising"
    elif delta < -threshold:
        trend = "falling"
    else:
        trend = "steady"

    # Format profile: show actual Hz for voiced segments, "quiet" for silent ones
    profile = [round(p) if p > 0 else "quiet" for p in pitches]
    return trend, pitch_range, profile
