from __future__ import annotations
"""
pipeline.py
-----------
Orchestrates the full SoundSentry pipeline:

  MicrophoneCapture
      → AudioFeatures  (frequency, energy, pitch trend)
      → DirectionDetector  (ITD + ILD → left/right/front/rear)
      → PreFilter  (fast heuristic gate)
      → GemmaClassifier  (sound type, urgency, alert message)
      → AlertSystem  (terminal + Phase 2 haptic/NC hooks)

This is the top-level loop used by the live scripts.
"""

import signal
import time
from dataclasses import dataclass

from rich.console import Console

from soundsentry.alert_system import AlertSystem
from soundsentry.audio_capture import MicrophoneCapture
from soundsentry.audio_features import extract_features
from soundsentry.direction_detector import DirectionDetector
from soundsentry.gemma_classifier import GemmaClassifier
from soundsentry.prefilter import PreFilter, PrefilterConfig

console = Console()


@dataclass
class PipelineStats:
    chunks_processed: int = 0
    chunks_classified: int = 0
    chunks_prefiltered: int = 0
    dangers_detected: int = 0
    start_time: float = 0.0

    @property
    def elapsed(self) -> float:
        return time.monotonic() - self.start_time


class SoundSentryPipeline:
    """
    Full real-time pipeline. Runs until interrupted.
    """

    def __init__(
        self,
        model: str = "gemma4:e2b",
        prefilter_config: PrefilterConfig | None = None,
        verbose: bool = False,
    ):
        self.verbose = verbose
        self.classifier = GemmaClassifier(model=model)
        self.prefilter = PreFilter(prefilter_config or PrefilterConfig())
        self.direction = DirectionDetector()
        self.alert = AlertSystem()
        self.capture = MicrophoneCapture()
        self.stats = PipelineStats()
        self._running = False

    def run(self) -> None:
        """Start the live pipeline. Blocks until Ctrl+C."""
        # Startup checks
        console.print("\n[bold cyan]SoundSentry[/bold cyan] — On-device Audio Safety\n")

        if not self.classifier.health_check():
            console.print(
                f"[bold red]Error:[/bold red] Ollama not running or {self.classifier.model} not found.\n"
                f"Run: [bold]ollama pull {self.classifier.model}[/bold] then [bold]ollama serve[/bold]"
            )
            return

        console.print(f"[green]✓[/green] Gemma 4 ready — Ollama (local)")
        console.print("[green]✓[/green] Microphone capture ready (stereo)")
        console.print("[green]✓[/green] Direction detector ready (ITD + ILD)")
        console.print("\nListening... [dim](Ctrl+C to stop)[/dim]\n")

        self.stats.start_time = time.monotonic()
        self._running = True

        # Handle Ctrl+C gracefully
        def _stop(sig, frame):
            self._running = False
            self.capture.stop()

        signal.signal(signal.SIGINT, _stop)

        try:
            for chunk in self.capture.stream():
                if not self._running:
                    break

                self.stats.chunks_processed += 1
                features = extract_features(chunk)

                # Direction detection — runs on every chunk, <1ms
                direction_result = self.direction.detect(chunk)
                if self.verbose:
                    console.print(
                        f"  [dim]direction: {direction_result.to_str()} "
                        f"| ITD={direction_result.itd_ms:.3f}ms "
                        f"ILD={direction_result.ild_db:.1f}dB[/dim]"
                    )

                # Pre-filter
                should_classify, reason = self.prefilter.should_classify(features)
                if not should_classify:
                    self.stats.chunks_prefiltered += 1
                    continue

                # Classify with Gemma — passes real direction from ITD+ILD
                if self.verbose:
                    console.print(
                        f"  [dim]Features: {features.to_description()} "
                        f"| ITD={direction_result.itd_ms:+.3f}ms "
                        f"ILD={direction_result.ild_db:+.1f}dB[/dim]"
                    )

                self.stats.chunks_classified += 1

                try:
                    result = self.classifier.classify(
                        features,
                        direction_hint=direction_result.direction,
                    )
                    self.alert.dispatch(result)
                    if result.is_danger:
                        self.stats.dangers_detected += 1

                except ValueError as e:
                    if self.verbose:
                        console.print(f"  [red]Classification error: {e}[/red]")
                except Exception as e:
                    if self.verbose:
                        console.print(f"  [red]Unexpected error: {e}[/red]")
                finally:
                    # Restart cooldown after classification (however long it took)
                    # so the next alert doesn't fire immediately on queued chunks
                    self.prefilter.extend_cooldown()

        finally:
            self._print_summary()

    def _print_summary(self) -> None:
        console.print(
            f"\n[dim]Session: {self.stats.elapsed:.0f}s · "
            f"Chunks: {self.stats.chunks_processed} · "
            f"Classified: {self.stats.chunks_classified} · "
            f"Dangers: {self.stats.dangers_detected}[/dim]\n"
        )
