"""
gemma_classifier.py
-------------------
Core intelligence layer: Gemma 4 via Ollama (local, on-device).

Given a natural-language description of acoustic features, Gemma classifies:
  - sound_type     : siren | horn | train | construction | voice | other | safe
  - urgency        : 1 (low) to 5 (immediate danger)
  - direction_hint : left | right | front | rear | unknown
  - alert_message  : human-readable instruction for the wearer
  - confidence     : 0.0 to 1.0
  - reasoning      : brief explanation (useful for debugging prompts)
"""

import json
import re
from typing import Literal

import ollama
from pydantic import BaseModel, Field, field_validator

from soundsentry.audio_features import AudioFeatures


# ── Output schema ──────────────────────────────────────────────────────────────

SoundType = Literal["siren", "horn", "train", "construction", "crowd", "voice", "other", "safe"]
Direction = Literal["left", "right", "front", "rear", "unknown"]


class ClassificationResult(BaseModel):
    """Structured output from Gemma 4."""
    sound_type: SoundType
    urgency: int = Field(ge=1, le=5)
    direction_hint: Direction
    alert_message: str = Field(max_length=120)
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str = Field(max_length=300)

    @field_validator("urgency")
    @classmethod
    def urgency_in_range(cls, v: int) -> int:
        return max(1, min(5, v))

    @property
    def is_danger(self) -> bool:
        return self.urgency >= 3 and self.sound_type not in ("safe", "voice", "other")

    @property
    def urgency_bar(self) -> str:
        filled = "█" * self.urgency
        empty = "░" * (5 - self.urgency)
        return filled + empty


# ── Prompts ────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are SoundSentry, an on-device AI safety system for noise-cancelling headphones.

Classify environmental sounds from raw acoustic measurements to protect pedestrians and cyclists.

You will receive numeric acoustic measurements. Use these reference ranges to classify:

SPECTRAL FLATNESS (most important signal):
- 0.000–0.050: pure tone — horn, siren, musical instrument
- 0.050–0.200: slightly noisy tone — could be horn/siren with room reverb
- 0.200–0.500: mixed — traffic rumble, engine, construction
- 0.500–1.000: broadband noise — crowd, rain, wind

DOMINANT FREQUENCY:
- <300 Hz: train horn, large truck, bass rumble
- 300–800 Hz: car/truck horn, low voice
- 800–2000 Hz: emergency siren (typical sweep range), high horn
- >2000 Hz: high-pitched siren, whistle

FREQUENCY PROGRESSION (siren vs horn):
- Siren: oscillates repeatedly, e.g. 900Hz → 1500Hz → 900Hz → 1500Hz (up-down-up-down)
- Horn: stays roughly flat, e.g. 800Hz → 810Hz → 790Hz → 800Hz
- Crowd/noise: random/scattered values with no pattern

ONSET SHARPNESS — most reliable horn vs siren signal:
- >0.6: sudden sharp attack → vehicle horn (honk). Sirens do NOT have sudden onset.
- <0.4: gradual sustained sound → siren wail, crowd, ambient

FREQUENCY PROFILE — "quiet" entries mean silence between sound bursts:
- Horn pattern: e.g. "quiet → 900Hz → 880Hz → quiet → quiet → 910Hz" (short bursts, silence between)
- Siren pattern: all segments voiced, regularly alternating high-low, e.g. "900Hz → 1500Hz → 900Hz → 1500Hz"
- If profile contains "quiet" entries mixed with voiced entries, this is a SHORT burst sound (horn), NOT a continuous siren

Sound types and urgency:
- siren (emergency vehicle): urgency 3-5
- horn (car/truck horn): urgency 3-4
- train (train horn): urgency 4-5
- construction: urgency 1-2
- crowd: urgency 1
- voice: urgency 1
- other: urgency 1-2
- safe: urgency 1 (silence, music, nature)

ALERT MESSAGE RULES — the wearer is a PEDESTRIAN or CYCLIST, not a driver:
- Use actions like: "Step aside", "Move to the pavement", "Stop and look", "Look left/right", "Stay alert"
- NEVER use driving terms: no "yield", no "pull over", no "merge", no "brake"
- Keep it under 60 characters, imperative tone, calm but urgent for danger levels

Respond ONLY with a valid JSON object:
{
  "sound_type": "siren|horn|train|construction|crowd|voice|other|safe",
  "urgency": 1-5,
  "direction_hint": "left|right|front|rear|unknown",
  "alert_message": "Short instruction for the wearer (max 100 chars)",
  "confidence": 0.0-1.0,
  "reasoning": "Brief explanation citing key measurements (max 200 chars)"
}"""


def build_user_prompt(features: AudioFeatures, direction_hint: str = "unknown") -> str:
    description = features.to_description()
    return f"""Classify this sound detected by headphone microphones:

Acoustic description: {description}

Additional context:
- Direction from stereo mic analysis: {direction_hint}
- Peak level: {features.peak_db:.1f} dB
- Spectral centroid: {features.spectral_centroid_hz:.0f} Hz

Respond with JSON only."""


# ── Classifier ─────────────────────────────────────────────────────────────────

class GemmaClassifier:
    """
    On-device Gemma 4 classifier via Ollama.

    Prerequisites:
        ollama pull gemma4:e2b
        ollama serve
    """

    def __init__(self, model: str = "gemma4:e2b"):
        self.model = model
        self._client = ollama.Client()

    def _parse_response(self, raw: str) -> ClassificationResult:
        # Strip markdown code fences
        raw = re.sub(r"```json\s*", "", raw)
        raw = re.sub(r"```\s*", "", raw)
        raw = raw.strip()

        # Primary: find a JSON object anywhere in the response
        json_match = re.search(r"\{.*\}", raw, re.DOTALL)
        if json_match:
            try:
                data = json.loads(json_match.group(0))
                return ClassificationResult(**data)
            except Exception:
                pass

        # Fallback: parse bullet-point format some model variants produce
        def last_match(pattern):
            hits = re.findall(pattern, raw, re.IGNORECASE)
            return hits[-1].strip() if hits else None

        sound_type   = last_match(r'`?sound_type`?\s*[:\-]\s*["\']?(\w+)["\']?')
        urgency_s    = last_match(r'`?urgency`?\s*[:\-]\s*(\d)')
        direction    = last_match(r'`?direction_hint`?\s*[:\-]\s*["\']?(\w+)["\']?')
        alert_msg    = last_match(r'`?alert_message`?\s*[:\-]\s*"([^"\n]+)"')
        confidence_s = last_match(r'`?confidence`?\s*[:\-]\s*([\d.]+)')
        reasoning    = last_match(r'`?reasoning`?\s*[:\-]\s*"([^"\n]+)"')

        if sound_type and urgency_s:
            try:
                data = {
                    "sound_type":     sound_type,
                    "urgency":        int(urgency_s),
                    "direction_hint": direction or "unknown",
                    "alert_message":  alert_msg or f"{sound_type.capitalize()} detected.",
                    "confidence":     float(confidence_s) if confidence_s else 0.7,
                    "reasoning":      reasoning or "",
                }
                return ClassificationResult(**data)
            except Exception as e:
                raise ValueError(f"Gemma bullet-point parse failed: {data}") from e

        raise ValueError(f"Gemma returned non-JSON: {raw[:300]!r}")

    def classify(
        self,
        features: AudioFeatures,
        direction_hint: str = "unknown",
    ) -> ClassificationResult:
        prompt = build_user_prompt(features, direction_hint)
        response = self._client.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            options={"temperature": 0.1, "num_predict": 300},
        )
        raw = response["message"]["content"].strip()
        return self._parse_response(raw)

    def classify_from_description(self, description: str) -> ClassificationResult:
        prompt = f"""Classify this sound detected by headphone microphones:

Acoustic description: {description}

Respond with JSON only."""
        response = self._client.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            options={"temperature": 0.1, "num_predict": 300},
        )
        raw = response["message"]["content"].strip()
        return self._parse_response(raw)

    def health_check(self) -> bool:
        """Verify Ollama is running and the model is available.
        Falls back to any installed Gemma model if the exact one isn't found."""
        try:
            response = self._client.list()
            available = [m.model for m in response.models]
            if any(self.model in m for m in available):
                return True
            fallback = next((m for m in available if "gemma" in m.lower()), None)
            if fallback:
                self.model = fallback
                return True
            return False
        except Exception:
            return False
