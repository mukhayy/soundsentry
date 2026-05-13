from __future__ import annotations
"""
audio_capture.py
----------------
Captures audio from the default microphone in real-time chunks.
Yields numpy arrays of raw audio samples to the pipeline.

Design notes:
  - Uses sounddevice for cross-platform mic access
  - Chunk size (CHUNK_DURATION_MS) controls latency vs. CPU tradeoff
  - Stereo capture preserved for future HRTF direction detection
"""

import queue
import threading
from dataclasses import dataclass
from typing import Generator

import numpy as np
import sounddevice as sd


# ── Constants ──────────────────────────────────────────────────────────────────

SAMPLE_RATE = 44100          # Hz — standard quality
CHUNK_DURATION_MS = 2500     # ms per chunk fed to pipeline
CHUNK_SAMPLES = int(SAMPLE_RATE * CHUNK_DURATION_MS / 1000)
CHANNELS = 2                 # Stereo — needed for future HRTF direction detection


# ── Data types ─────────────────────────────────────────────────────────────────

@dataclass
class AudioChunk:
    """One chunk of raw audio from the microphone."""
    samples: np.ndarray      # shape: (CHUNK_SAMPLES, CHANNELS)
    sample_rate: int
    chunk_index: int

    @property
    def mono(self) -> np.ndarray:
        """Mono downmix for feature extraction."""
        if self.samples.ndim == 1:
            return self.samples
        return self.samples.mean(axis=1)

    @property
    def is_stereo(self) -> bool:
        return self.samples.ndim == 2 and self.samples.shape[1] >= 2

    @property
    def left(self) -> np.ndarray:
        """Left channel. Falls back to mono if device only has one channel."""
        return self.samples[:, 0]

    @property
    def right(self) -> np.ndarray:
        """Right channel. Falls back to left channel on mono devices."""
        if self.is_stereo:
            return self.samples[:, 1]
        return self.samples[:, 0]

    @property
    def duration_ms(self) -> float:
        return len(self.samples) / self.sample_rate * 1000


# ── Capture ────────────────────────────────────────────────────────────────────

class MicrophoneCapture:
    """
    Streams audio from the default microphone.

    Usage:
        capture = MicrophoneCapture()
        for chunk in capture.stream():
            process(chunk)
    """

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        chunk_samples: int = CHUNK_SAMPLES,
        channels: int = CHANNELS,
        device: int | None = None,
    ):
        self.sample_rate = sample_rate
        self.chunk_samples = chunk_samples
        self.channels = channels
        self.device = device
        self._queue: queue.Queue[AudioChunk] = queue.Queue(maxsize=10)
        self._stop_event = threading.Event()
        self._chunk_index = 0

    def _callback(self, indata: np.ndarray, frames: int, time, status) -> None:
        """Called by sounddevice on each audio chunk. Must be fast."""
        if status:
            pass  # e.g. input overflow — log in production
        chunk = AudioChunk(
            samples=indata.copy(),
            sample_rate=self.sample_rate,
            chunk_index=self._chunk_index,
        )
        self._chunk_index += 1
        try:
            self._queue.put_nowait(chunk)
        except queue.Full:
            # Drop oldest chunk if pipeline is too slow
            try:
                self._queue.get_nowait()
                self._queue.put_nowait(chunk)
            except queue.Empty:
                pass

    def stream(self) -> Generator[AudioChunk, None, None]:
        """Generator: yields AudioChunk objects from the microphone.
        Tries stereo first; falls back to mono if the device doesn't support it.
        """
        self._stop_event.clear()

        # Determine how many channels the device actually supports
        channels = self.channels
        try:
            info = sd.query_devices(self.device, kind="input")
            max_ch = int(info["max_input_channels"])
            if max_ch < channels:
                channels = max_ch
        except Exception:
            pass

        with sd.InputStream(
            samplerate=self.sample_rate,
            blocksize=self.chunk_samples,
            channels=channels,
            dtype=np.float32,
            device=self.device,
            callback=self._callback,
        ):
            while not self._stop_event.is_set():
                try:
                    yield self._queue.get(timeout=1.0)
                except queue.Empty:
                    continue

    def stop(self) -> None:
        self._stop_event.set()


def list_devices() -> None:
    """Print available audio input devices."""
    print(sd.query_devices())
