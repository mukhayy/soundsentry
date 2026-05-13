from __future__ import annotations
"""
scripts/run_live.py
-------------------
Run SoundSentry with real microphone input.

Usage:
    python scripts/run_live.py
    python scripts/run_live.py --verbose
    python scripts/run_live.py --list-devices
    python scripts/run_live.py --device 2
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import click
from soundsentry.audio_capture import list_devices
from soundsentry.pipeline import SoundSentryPipeline
from soundsentry.prefilter import PrefilterConfig


@click.command()
@click.option("--ollama", "use_ollama", is_flag=True, required=True,
              help="Run Gemma 4 locally via Ollama")
@click.option("--model", default="gemma4:e2b", help="Ollama model name")
@click.option("--verbose", is_flag=True, help="Show pre-filter decisions and features")
@click.option("--list-devices", "show_devices", is_flag=True, help="List audio devices and exit")
@click.option("--device", default=None, type=int, help="Microphone device index")
@click.option("--sensitivity", default="medium",
              type=click.Choice(["low", "medium", "high"]),
              help="Pre-filter sensitivity")
def main(use_ollama, model, verbose, show_devices, device, sensitivity):
    # type: (bool, str, bool, bool, int, str) -> None
    """Run SoundSentry with live microphone input."""

    if show_devices:
        list_devices()
        return

    configs = {
        "low":    PrefilterConfig(min_rms_db=-25.0, cooldown_seconds=3.0),
        "medium": PrefilterConfig(min_rms_db=-35.0, cooldown_seconds=2.0),
        "high":   PrefilterConfig(min_rms_db=-45.0, cooldown_seconds=1.0),
    }

    pipeline = SoundSentryPipeline(
        model=model,
        prefilter_config=configs[sensitivity],
        verbose=verbose,
    )
    pipeline.capture.device = device
    pipeline.run()


if __name__ == "__main__":
    main()
