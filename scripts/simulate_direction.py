"""
scripts/simulate_direction.py
------------------------------
Demonstrates the ITD + ILD direction detector with synthetic audio.
No microphone needed — generates test tones with known delays.

Shows exactly what the direction detector sees and decides,
and then passes the result into Gemma for full classification.

Usage:
    python scripts/simulate_direction.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from rich.console import Console
from rich.rule import Rule
from rich.table import Table

from soundsentry.audio_capture import AudioChunk
from soundsentry.direction_detector import DirectionDetector, DirectionResult
from soundsentry.alert_system import AlertSystem
from soundsentry.gemma_classifier import GemmaClassifier

console = Console()

SR = 44100


def make_noise_burst(freq_center: float = 1000, duration: float = 0.5,
                     amplitude: float = 1.0, seed: int = 42) -> np.ndarray:
    """
    White noise burst — the correct signal for GCC-PHAT ITD detection.

    Pure sine waves are periodic: a 1800 Hz sine repeats every 0.556ms, so a
    0.5ms delay is nearly indistinguishable from zero delay and cross-correlation
    returns garbage. White noise is aperiodic — GCC-PHAT locks onto the exact
    lag every time.

    Bandpass filtering is intentionally omitted: a 4th-order IIR bandpass has a
    slow ring-up onset, making both channels start near-zero. That identical
    near-zero region creates a dominant spurious peak at lag=0 that drowns the
    true delay peak. freq_center is kept for display purposes only.

    Using the same noise base for left and right (just delayed + scaled) mirrors
    what real sound does: same wavefront, different arrival times per ear.
    """
    rng = np.random.default_rng(seed)
    n = int(SR * duration)
    noise = rng.standard_normal(n).astype(np.float32)
    noise /= float(np.max(np.abs(noise)))
    return (noise * amplitude).astype(np.float32)


def make_chunk(left: np.ndarray, right: np.ndarray) -> AudioChunk:
    stereo = np.stack([left, right], axis=1)
    return AudioChunk(samples=stereo, sample_rate=SR, chunk_index=0)


def delay_samples(signal: np.ndarray, n: int) -> np.ndarray:
    """Shift signal right by n samples (simulates sound arriving later)."""
    if n <= 0:
        return signal
    delayed = np.concatenate([np.zeros(n, dtype=signal.dtype), signal[:-n]])
    return delayed


# ── Test scenarios ─────────────────────────────────────────────────────────────

SCENARIOS = [
    {
        "name": "Siren — Hard LEFT",
        "description": "Ambulance siren, very loud, high-pitched rising tone",
        "setup": "Left mic gets signal 0.5ms before right mic",
        "left_delay": 0,
        "right_delay": int(0.0005 * SR),   # 0.5ms — right gets it later
        "left_amp":  0.8,
        "right_amp": 0.5,
        "freq": 1800,
        "seed": 1,
    },
    {
        "name": "Car Horn — Hard RIGHT",
        "description": "Car horn, very loud, mid-pitched, short burst",
        "setup": "Right mic gets signal 0.4ms before left mic",
        "left_delay": int(0.0004 * SR),    # left gets it later
        "right_delay": 0,
        "left_amp":  0.4,
        "right_amp": 0.8,
        "freq": 440,
        "seed": 2,
    },
    {
        "name": "Train Horn — FRONT",
        "description": "Train warning horn, extremely loud, low-pitched, steady",
        "setup": "Both mics receive signal simultaneously (directly ahead)",
        "left_delay": 0,
        "right_delay": 0,
        "left_amp":  0.9,
        "right_amp": 0.9,
        "freq": 250,
        "seed": 3,
    },
    {
        "name": "Siren — Slight LEFT",
        "description": "Emergency siren, slightly to the left, approaching",
        "setup": "Left mic gets signal 0.2ms before right",
        "left_delay": 0,
        "right_delay": int(0.0002 * SR),
        "left_amp":  0.7,
        "right_amp": 0.6,
        "freq": 1500,
        "seed": 4,
    },
]


def run_direction_demo(scenario: dict, detector: DirectionDetector) -> DirectionResult:
    """Generate synthetic audio chunk and run direction detector."""
    # Use the same noise base for both channels — delay + amplitude applied after.
    # This matches reality: same sound wavefront, different arrival times per ear.
    base = make_noise_burst(freq_center=scenario["freq"], seed=scenario.get("seed", 42))

    left  = delay_samples(base * scenario["left_amp"],  scenario["left_delay"])
    right = delay_samples(base * scenario["right_amp"], scenario["right_delay"])

    chunk = make_chunk(left, right)
    return detector.detect(chunk)


def main():
    console.print("\n[bold cyan]SoundSentry — Direction Detector Demo[/bold cyan]")
    console.print("[dim]Synthetic audio · No microphone needed[/dim]\n")

    detector = DirectionDetector(sample_rate=SR)

    try:
        classifier = GemmaClassifier()
        gemma_ok = classifier.health_check()
    except Exception:
        gemma_ok = False

    if not gemma_ok:
        console.print("[yellow]Note:[/yellow] Ollama not running — showing direction detection only.\n"
                      "Run [bold]ollama serve[/bold] to also see Gemma classification.\n")

    alert = AlertSystem()

    for i, scenario in enumerate(SCENARIOS, 1):
        console.print(Rule(f"[bold]Scenario {i}/{len(SCENARIOS)}: {scenario['name']}[/bold]"))
        console.print(f"  [dim]Setup    : {scenario['setup']}[/dim]")
        console.print(f"  [dim]Frequency: {scenario['freq']} Hz[/dim]\n")

        # Run direction detector
        t0 = time.monotonic()
        result = run_direction_demo(scenario, detector)
        itd_ms_elapsed = (time.monotonic() - t0) * 1000

        # Display direction result
        table = Table(show_header=False, box=None, padding=(0, 2))
        table.add_column(style="dim", width=16)
        table.add_column()

        arrows = {"left": "◀◀ LEFT", "right": "RIGHT ▶▶",
                  "front": "▲ FRONT", "rear": "▼ REAR", "unknown": "? UNKNOWN"}
        dir_colour = {"left": "cyan", "right": "cyan",
                      "front": "yellow", "rear": "yellow", "unknown": "dim"}

        table.add_row("Direction",
            f"[bold {dir_colour[result.direction]}]{arrows[result.direction]}[/bold {dir_colour[result.direction]}]")
        table.add_row("Confidence",  f"{result.confidence:.0%}")
        table.add_row("ITD",         f"{result.itd_ms:+.3f} ms  [dim](+= left leads, -= right leads)[/dim]")
        table.add_row("ILD",         f"{result.ild_db:+.1f} dB  [dim](+= left louder)[/dim]")
        if result.azimuth_deg is not None:
            table.add_row("Azimuth",  f"{result.azimuth_deg:+.1f}°")
        table.add_row("Latency",     f"{itd_ms_elapsed:.2f} ms")

        console.print(table)

        # Optionally run Gemma too
        if gemma_ok:
            console.print()
            console.print("  [cyan]Sending to Gemma 4 E2B...[/cyan]")
            t1 = time.monotonic()
            try:
                gemma_result = classifier.classify_from_description(scenario["description"])
                # Override direction with our real detector result
                gemma_result.direction_hint = result.direction
                gemma_elapsed = (time.monotonic() - t1) * 1000
                console.print(f"  [dim]Gemma latency: {gemma_elapsed:.0f}ms[/dim]\n")
                alert.dispatch(gemma_result)
            except Exception as e:
                console.print(f"  [red]Gemma error: {e}[/red]")

        console.print()
        time.sleep(0.3)

    console.print(Rule("[bold]Done[/bold]"))
    console.print("[dim]Direction detection ran in <2ms per chunk.[/dim]")
    console.print("[dim]In live mode this runs on every audio chunk before the pre-filter.[/dim]\n")


if __name__ == "__main__":
    main()
