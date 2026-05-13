"""
scripts/simulate.py
-------------------
Run SoundSentry through a set of test sound scenarios without a microphone.
Sends text descriptions directly to Gemma 4 and shows the full alert output.

Perfect for:
  - Testing the Gemma prompt quality
  - Running on CI / without hardware
  - Benchmarking latency

Usage:
    python scripts/simulate.py
    python scripts/simulate.py --verbose
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import click
from rich.console import Console
from rich.rule import Rule

from soundsentry.alert_system import AlertSystem
from soundsentry.gemma_classifier import GemmaClassifier

console = Console()

# ── Test scenarios ─────────────────────────────────────────────────────────────

SCENARIOS = [
    {
        "name": "Ambulance Siren",
        "description": (
            "very loud sound, high-pitched (1800 Hz dominant frequency), "
            "tonal/harmonic texture, energy concentrated in high frequencies (siren/whistle range), "
            "rising then falling pitch pattern repeating, sudden onset. Duration: 800ms."
        ),
        "expected_type": "siren",
        "expected_urgency_min": 3,
    },
    {
        "name": "Car Horn — Close",
        "description": (
            "very loud sound, mid-pitched (400 Hz dominant frequency), "
            "tonal texture, energy concentrated in mid frequencies (voice/horn range), "
            "steady pitch, sudden sharp onset. Duration: 600ms."
        ),
        "expected_type": "horn",
        "expected_urgency_min": 3,
    },
    {
        "name": "Train Warning Horn",
        "description": (
            "extremely loud deep horn blast, low-pitched (250 Hz dominant frequency), "
            "strong harmonic texture, characteristic railway warning horn, "
            "long sustained single note, very sudden onset, felt as much as heard. Duration: 1200ms."
        ),
        "expected_type": "train",
        "expected_urgency_min": 4,
    },
    {
        "name": "Background Traffic (Safe)",
        "description": (
            "quiet distant road noise, low rumble (80 Hz dominant frequency), "
            "diffuse broadband texture with no tonal component, no sudden events, "
            "continuous ambient background hum from distant vehicles, gradual onset. Duration: 500ms."
        ),
        "expected_type": "safe",
        "expected_urgency_min": 1,
    },
    {
        "name": "Construction Noise",
        "description": (
            "loud irregular mechanical noise, broadband with impacts around 500 Hz, "
            "aperiodic hammering and drilling sounds, no tonal or harmonic structure, "
            "non-vehicle mechanical work noise, irregular bursts. Duration: 700ms."
        ),
        "expected_type": "construction",
        "expected_urgency_min": 1,
    },
    {
        "name": "Police Siren — Fast Approach",
        "description": (
            "very loud, rapidly rising frequency (starting 800 Hz going to 2000 Hz), "
            "tonal with harmonic overtones, energy concentrated in high frequencies, "
            "rising pitch trend, strong sudden onset. Duration: 1000ms."
        ),
        "expected_type": "siren",
        "expected_urgency_min": 4,
    },
]


# ── Runner ─────────────────────────────────────────────────────────────────────

@click.command()
@click.option("--model", default="gemma4:e2b", help="Ollama model name")
@click.option("--verbose", is_flag=True, help="Show reasoning from Gemma")
def main(model, verbose):
    # type: (str, bool) -> None
    """Simulate SoundSentry with predefined sound scenarios."""

    console.print("\n[bold cyan]SoundSentry Simulator[/bold cyan]\n")

    classifier = GemmaClassifier(model=model)
    alert = AlertSystem()

    if not classifier.health_check():
        console.print(
            "[bold red]Error:[/bold red] Ollama not running or model not found.\n"
            "Run: [bold]ollama pull gemma4:e2b[/bold] then [bold]ollama serve[/bold]"
        )
        sys.exit(1)

    console.print(f"[green]✓[/green] Gemma 4 via Ollama — {classifier.model}\n")

    passed = 0
    failed = 0

    for i, scenario in enumerate(SCENARIOS, 1):
        console.print(Rule(f"[bold]Scenario {i}/{len(SCENARIOS)}: {scenario['name']}[/bold]"))
        console.print(f"[dim]Description: {scenario['description'][:80]}...[/dim]\n")

        t0 = time.monotonic()
        try:
            result = classifier.classify_from_description(scenario["description"])
            elapsed = (time.monotonic() - t0) * 1000

            alert.dispatch(result)

            if verbose:
                console.print(f"  [dim italic]Reasoning: {result.reasoning}[/dim italic]")

            # Validation
            # "safe" and "other" are both non-threatening — treat as equivalent
            expected = scenario["expected_type"]
            actual = result.sound_type
            safe_equivalent = {actual, expected} <= {"safe", "other"}
            type_ok = actual == expected or safe_equivalent
            urgency_ok = result.urgency >= scenario["expected_urgency_min"]
            ok = type_ok and urgency_ok

            status = "[green]PASS[/green]" if ok else "[red]FAIL[/red]"
            console.print(
                f"\n  {status} · type={result.sound_type} (expected={scenario['expected_type']}) · "
                f"urgency={result.urgency} (min={scenario['expected_urgency_min']}) · "
                f"latency={elapsed:.0f}ms"
            )

            if ok:
                passed += 1
            else:
                failed += 1

        except ValueError as e:
            console.print(f"  [red]ERROR: {e}[/red]")
            failed += 1

        console.print()
        time.sleep(0.5)  # Brief pause between scenarios

    # Summary
    console.print(Rule("[bold]Results[/bold]"))
    total = passed + failed
    console.print(f"  Passed: [green]{passed}/{total}[/green]")
    if failed:
        console.print(f"  Failed: [red]{failed}/{total}[/red]")
    console.print()


if __name__ == "__main__":
    main()
