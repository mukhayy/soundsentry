"""
alert_system.py
---------------
Dispatches alerts when a danger sound is classified.

Phase 1 (this repo): Terminal display only.
Phase 2 hooks (stubbed): Haptic feedback, NC cutoff, spatial audio alert.

Alert levels:
  1-2  INFO     : Log only, no user disruption
  3    WARN     : Visual alert (terminal flash)
  4    DANGER   : Bold alert + sound cue (bell)
  5    CRITICAL : All of the above + NC cutoff instruction
"""

import sys

from rich.console import Console
from rich.text import Text

from soundsentry.gemma_classifier import ClassificationResult


# ── Console setup ──────────────────────────────────────────────────────────────

console = Console()

URGENCY_COLOURS = {
    1: "dim white",
    2: "yellow",
    3: "bold yellow",
    4: "bold red",
    5: "bold red on white",
}

URGENCY_LABELS = {
    1: "ℹ INFO",
    2: "⚡ NOTICE",
    3: "⚠  WARNING",
    4: "🚨 DANGER",
    5: "🆘 CRITICAL",
}

DIRECTION_ARROWS = {
    "left":    "◀ LEFT",
    "right":   "RIGHT ▶",
    "front":   "▲ FRONT",
    "rear":    "▼ REAR",
    "unknown": "? UNKNOWN DIRECTION",
}

SOUND_ICONS = {
    "siren":        "🚨",
    "horn":         "📣",
    "train":        "🚂",
    "construction": "🔨",
    "crowd":        "👥",
    "voice":        "🗣",
    "other":        "🔊",
    "safe":         "✅",
}


# ── Alert dispatcher ───────────────────────────────────────────────────────────

class AlertSystem:

    def dispatch(self, result: ClassificationResult) -> None:
        """Main dispatch method. Routes to correct alert level."""
        self._print(result)

        # Stub hooks — implement in Phase 2
        if result.urgency >= 3:
            self._hook_haptic(result)
        if result.urgency >= 4:
            self._hook_nc_cutoff(result)

    def _print(self, result: ClassificationResult) -> None:
        """Uniform single-line log for all results. Danger shown in red."""
        icon  = SOUND_ICONS.get(result.sound_type, "🔊")
        arrow = DIRECTION_ARROWS.get(result.direction_hint, "?")
        bar   = result.urgency_bar
        is_danger = result.is_danger

        if is_danger:
            colour = "bold red" if result.urgency < 5 else "bold white on red"
        else:
            colour = "dim white"

        console.print(
            f"  [{colour}]{icon}  {result.sound_type.upper():12s}"
            f"  {arrow:12s}"
            f"  {bar}  {result.urgency}/5"
            f"  → {result.alert_message}[/{colour}]"
        )

        if result.urgency >= 4:
            sys.stdout.write("\a")
            sys.stdout.flush()

    # ── Phase 2 stubs ──────────────────────────────────────────────────────────

    def _hook_haptic(self, result: ClassificationResult) -> None:
        """
        STUB — Phase 2: Trigger haptic feedback on the correct earcup.

        Implementation will:
        - Connect to headphone via Bluetooth SDK
        - Map direction_hint to left/right earcup motor
        - Vibration intensity scales with urgency
        """
        pass

    def _hook_nc_cutoff(self, result: ClassificationResult) -> None:
        """
        STUB — Phase 2: Disable noise cancellation.

        Implementation will:
        - Use headphone SDK (Sony Headphones Connect API, etc.)
        - Or trigger phone audio system to cut NC profile
        - Restore NC after 10 seconds if no further danger detected
        """
        pass

    def _hook_spatial_audio_alert(self, result: ClassificationResult) -> None:
        """
        STUB — Phase 2: Play a directional audio cue in the correct ear.

        Implementation will:
        - Pan a sharp alert tone to direction_hint ear (left/right)
        - Optionally: text-to-speech the alert_message
        """
        pass
