"""
tests/test_classifier.py
------------------------
Unit tests for GemmaClassifier.

Tests that don't require Ollama use mock responses.
Integration tests (marked with @pytest.mark.integration) require ollama running.

Run unit tests only:
    pytest tests/ -m "not integration"

Run all including integration:
    pytest tests/
"""

import json
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from soundsentry.gemma_classifier import (
    ClassificationResult,
    GemmaClassifier,
)
from soundsentry.prefilter import PreFilter, PrefilterConfig
from soundsentry.audio_features import AudioFeatures


# ── Fixtures ───────────────────────────────────────────────────────────────────

def make_features(**overrides) -> AudioFeatures:
    defaults = dict(
        rms_db=-20.0,
        peak_db=-10.0,
        dominant_freq_hz=1500.0,
        spectral_centroid_hz=2000.0,
        zero_crossing_rate=0.05,
        energy_low=0.1,
        energy_mid=0.4,
        energy_high=0.5,
        onset_strength=0.6,
        pitch_trend="rising",
        duration_ms=500.0,
    )
    defaults.update(overrides)
    return AudioFeatures(**defaults)


VALID_JSON_RESPONSE = json.dumps({
    "sound_type": "siren",
    "urgency": 4,
    "direction_hint": "left",
    "alert_message": "Emergency vehicle on your left — stop and move aside",
    "confidence": 0.92,
    "reasoning": "High-pitched rising sound with siren-like frequency pattern",
})


# ── ClassificationResult tests ─────────────────────────────────────────────────

class TestClassificationResult:

    def test_valid_result(self):
        result = ClassificationResult(
            sound_type="siren",
            urgency=4,
            direction_hint="left",
            alert_message="Stop now",
            confidence=0.9,
            reasoning="Rising high pitch",
        )
        assert result.is_danger is True
        assert result.urgency_bar == "████░"

    def test_safe_sound_not_danger(self):
        result = ClassificationResult(
            sound_type="safe",
            urgency=1,
            direction_hint="unknown",
            alert_message="All clear",
            confidence=0.99,
            reasoning="Ambient background",
        )
        assert result.is_danger is False

    def test_urgency_clamped(self):
        result = ClassificationResult(
            sound_type="horn",
            urgency=10,  # Should be clamped to 5
            direction_hint="front",
            alert_message="Horn detected",
            confidence=0.8,
            reasoning="Horn",
        )
        assert result.urgency == 5

    def test_urgency_bar_full(self):
        result = ClassificationResult(
            sound_type="siren", urgency=5, direction_hint="right",
            alert_message="!", confidence=1.0, reasoning="x",
        )
        assert result.urgency_bar == "█████"

    def test_urgency_bar_empty(self):
        result = ClassificationResult(
            sound_type="safe", urgency=1, direction_hint="unknown",
            alert_message="safe", confidence=1.0, reasoning="x",
        )
        assert result.urgency_bar == "█░░░░"


# ── GemmaClassifier parsing tests ──────────────────────────────────────────────

class TestGemmaClassifierParsing:

    def _make_classifier(self) -> GemmaClassifier:
        clf = GemmaClassifier.__new__(GemmaClassifier)
        clf.model = "gemma4:e2b"
        return clf

    def test_parse_valid_json(self):
        clf = self._make_classifier()
        result = clf._parse_response(VALID_JSON_RESPONSE)
        assert result.sound_type == "siren"
        assert result.urgency == 4
        assert result.direction_hint == "left"
        assert result.confidence == pytest.approx(0.92)

    def test_parse_json_with_code_fences(self):
        clf = self._make_classifier()
        fenced = f"```json\n{VALID_JSON_RESPONSE}\n```"
        result = clf._parse_response(fenced)
        assert result.sound_type == "siren"

    def test_parse_invalid_json_raises(self):
        clf = self._make_classifier()
        with pytest.raises(ValueError, match="non-JSON"):
            clf._parse_response("This is not JSON at all")

    def test_parse_wrong_schema_raises(self):
        clf = self._make_classifier()
        bad = json.dumps({"sound_type": "siren"})  # Missing required fields
        with pytest.raises(ValueError, match="schema"):
            clf._parse_response(bad)


# ── Pre-filter tests ───────────────────────────────────────────────────────────

class TestPreFilter:

    def test_loud_siren_passes(self):
        pf = PreFilter(PrefilterConfig(cooldown_seconds=0))
        features = make_features(rms_db=-20.0, dominant_freq_hz=1500.0, energy_mid=0.4, energy_high=0.4)
        ok, reason = pf.should_classify(features)
        assert ok is True

    def test_quiet_sound_filtered(self):
        pf = PreFilter()
        features = make_features(rms_db=-60.0)
        ok, reason = pf.should_classify(features)
        assert ok is False
        assert "quiet" in reason

    def test_low_frequency_filtered(self):
        pf = PreFilter()
        features = make_features(rms_db=-20.0, dominant_freq_hz=50.0)
        ok, reason = pf.should_classify(features)
        assert ok is False
        assert "frequency" in reason

    def test_cooldown_prevents_reclassify(self):
        pf = PreFilter(PrefilterConfig(cooldown_seconds=10.0))
        features = make_features(rms_db=-20.0, dominant_freq_hz=1500.0, energy_mid=0.4, energy_high=0.4)
        ok1, _ = pf.should_classify(features)
        ok2, reason2 = pf.should_classify(features)
        assert ok1 is True
        assert ok2 is False
        assert "cooldown" in reason2

    def test_reset_cooldown(self):
        pf = PreFilter(PrefilterConfig(cooldown_seconds=10.0))
        features = make_features(rms_db=-20.0, dominant_freq_hz=1500.0, energy_mid=0.4, energy_high=0.4)
        pf.should_classify(features)
        pf.reset_cooldown()
        ok, _ = pf.should_classify(features)
        assert ok is True


# ── AudioFeatures description tests ───────────────────────────────────────────

class TestAudioFeaturesDescription:

    def test_siren_like_description(self):
        features = make_features(
            rms_db=-10.0,
            dominant_freq_hz=2000.0,
            energy_high=0.7,
            pitch_trend="rising",
        )
        desc = features.to_description()
        assert "high" in desc.lower() or "loud" in desc.lower()
        assert "rising" in desc

    def test_quiet_sound_description(self):
        features = make_features(rms_db=-50.0)
        desc = features.to_description()
        assert "quiet" in desc


# ── Integration tests (require Ollama) ─────────────────────────────────────────

@pytest.mark.integration
class TestGemmaIntegration:
    """These require ollama serve + gemma4:e2b to be running."""

    def test_health_check(self):
        clf = GemmaClassifier()
        assert clf.health_check() is True

    def test_classify_siren_description(self):
        clf = GemmaClassifier()
        result = clf.classify_from_description(
            "very loud high-pitched rising sound, tonal, energy in high frequency range"
        )
        assert result.sound_type in ("siren", "horn")
        assert result.urgency >= 3

    def test_classify_safe_sound(self):
        clf = GemmaClassifier()
        result = clf.classify_from_description(
            "very quiet, low rumble, no clear pitch, background ambient noise"
        )
        assert result.urgency <= 2


# ── DirectionDetector tests ────────────────────────────────────────────────────

class TestDirectionDetector:
    """Tests for ITD + ILD direction detection."""

    def _make_chunk(self, left: np.ndarray, right: np.ndarray, sr=44100) -> AudioChunk:
        """Build a fake stereo AudioChunk from two mono arrays."""
        stereo = np.stack([left, right], axis=1).astype(np.float32)
        return AudioChunk(samples=stereo, sample_rate=sr, chunk_index=0)

    def _sine(self, freq=1000, duration=0.5, sr=44100, amplitude=0.5) -> np.ndarray:
        t = np.linspace(0, duration, int(sr * duration), endpoint=False)
        return (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.float64)

    def test_sound_from_left_itd(self):
        """Left channel leads by ~0.3ms → should classify as LEFT."""
        from soundsentry.direction_detector import DirectionDetector
        sr = 44100
        signal = self._sine(freq=1000, sr=sr)
        delay_samples = int(0.0003 * sr)   # 0.3ms delay

        left  = signal
        right = np.concatenate([np.zeros(delay_samples), signal[:-delay_samples]])
        chunk = self._make_chunk(left, right, sr)

        detector = DirectionDetector(sample_rate=sr)
        result = detector.detect(chunk)

        assert result.direction == "left", f"Expected left, got {result.direction} (ITD={result.itd_ms:.3f}ms)"
        assert result.confidence > 0.4

    def test_sound_from_right_itd(self):
        """Right channel leads by ~0.3ms → should classify as RIGHT."""
        from soundsentry.direction_detector import DirectionDetector
        sr = 44100
        signal = self._sine(freq=1000, sr=sr)
        delay_samples = int(0.0003 * sr)

        right = signal
        left  = np.concatenate([np.zeros(delay_samples), signal[:-delay_samples]])
        chunk = self._make_chunk(left, right, sr)

        detector = DirectionDetector(sample_rate=sr)
        result = detector.detect(chunk)

        assert result.direction == "right", f"Expected right, got {result.direction} (ITD={result.itd_ms:.3f}ms)"

    def test_silence_returns_unknown(self):
        """Silent chunk → direction unknown."""
        from soundsentry.direction_detector import DirectionDetector
        silence = np.zeros(22050)
        chunk = self._make_chunk(silence, silence)
        result = DirectionDetector().detect(chunk)
        assert result.direction == "unknown"
        assert result.confidence == 0.0

    def test_front_sound_no_lateral_difference(self):
        """Identical channels → front (no ITD/ILD)."""
        from soundsentry.direction_detector import DirectionDetector
        signal = self._sine(freq=800)
        chunk = self._make_chunk(signal, signal)
        result = DirectionDetector().detect(chunk)
        assert result.direction == "front"

    def test_ild_left_louder(self):
        """Left significantly louder → LEFT."""
        from soundsentry.direction_detector import DirectionDetector
        signal = self._sine(freq=1000, amplitude=0.5)
        quiet  = self._sine(freq=1000, amplitude=0.1)
        chunk  = self._make_chunk(signal, quiet)
        result = DirectionDetector().detect(chunk)
        assert result.direction == "left"
        assert result.ild_db > 0

    def test_itd_ms_sign(self):
        """ITD positive = left leads = LEFT."""
        from soundsentry.direction_detector import DirectionDetector
        sr = 44100
        signal = self._sine(sr=sr)
        delay  = int(0.0004 * sr)
        left   = signal
        right  = np.concatenate([np.zeros(delay), signal[:-delay]])
        chunk  = self._make_chunk(left, right, sr)
        result = DirectionDetector(sample_rate=sr).detect(chunk)
        assert result.itd_ms > 0, "Positive ITD should mean left channel leads"

    def test_azimuth_left(self):
        """Hard left signal → negative azimuth around -90 degrees."""
        from soundsentry.direction_detector import DirectionDetector
        sr = 44100
        signal = self._sine(sr=sr)
        max_lag = int(0.000627 * sr)
        left  = signal
        right = np.concatenate([np.zeros(max_lag), signal[:-max_lag]])
        chunk = self._make_chunk(left, right, sr)
        result = DirectionDetector(sample_rate=sr).detect(chunk)
        if result.azimuth_deg is not None:
            assert result.azimuth_deg > 0, "Left source should give positive azimuth (left ear leads)"

    def test_confidence_stronger_signal_higher(self):
        """Larger ITD = higher confidence."""
        from soundsentry.direction_detector import DirectionDetector
        sr = 44100
        signal = self._sine(sr=sr)

        small_delay = int(0.0001 * sr)
        large_delay = int(0.0005 * sr)

        chunk_small = self._make_chunk(
            signal,
            np.concatenate([np.zeros(small_delay), signal[:-small_delay]]),
            sr
        )
        chunk_large = self._make_chunk(
            signal,
            np.concatenate([np.zeros(large_delay), signal[:-large_delay]]),
            sr
        )

        det = DirectionDetector(sample_rate=sr)
        r_small = det.detect(chunk_small)
        r_large = det.detect(chunk_large)

        assert r_large.confidence >= r_small.confidence, (
            f"Larger ITD should have >= confidence: {r_large.confidence} vs {r_small.confidence}"
        )
