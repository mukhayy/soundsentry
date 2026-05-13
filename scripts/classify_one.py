"""
scripts/classify_one.py
-----------------------
Classify a single sound description from the command line.
Useful for quickly testing and tuning the Gemma prompt.

Usage:
    python scripts/classify_one.py --description "loud rising siren sound"
    python scripts/classify_one.py -d "car horn, very close, mid pitched"
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import click
from rich.console import Console
from soundsentry.alert_system import AlertSystem
from soundsentry.gemma_classifier import GemmaClassifier

console = Console()


@click.command()
@click.option("--description", "-d", required=True, help="Sound description to classify")
@click.option("--model", default="gemma4:e2b", help="Ollama model name")
def main(description, model):
    # type: (str, str) -> None
    """Classify a single sound description with Gemma 4 via Ollama."""

    console.print(f"\n[cyan]Input:[/cyan] {description}\n")

    classifier = GemmaClassifier(model=model)
    alert = AlertSystem()

    try:
        result = classifier.classify_from_description(description)
        alert.dispatch(result)
        console.print(f"\n[dim]Reasoning: {result.reasoning}[/dim]")
    except ValueError as e:
        console.print(f"[red]Error: {e}[/red]")
        sys.exit(1)


if __name__ == "__main__":
    main()
