"""Hardware-independent control state for the visualizer.

The values in this module are intentionally plain normalized state.  The
pygame HUD writes them today; GPIO rotary-encoder handlers can write the same
API later without touching rendering or audio code.
"""

from __future__ import annotations

from dataclasses import dataclass


MODE_COUNT = 5


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


@dataclass
class ControlState:
    """Normalized user-controllable visualizer state.

    knob_1: grain density / sand size ("Grains")
    knob_2: frequency-to-pattern scaling ("Hz Scale")
    knob_3: blend between Chladni nodes and harmonic overtones
    knob_4: audio response smoothing ("Smooth")
    knob_5: plate brightness dimmer ("Dim")
    active_mode: visual mode index, currently 0 through 4
    """

    knob_1: float = 0.55
    knob_2: float = 0.50
    knob_3: float = 0.50
    knob_4: float = 0.30
    knob_5: float = 1.00
    active_mode: int = 1

    def __post_init__(self) -> None:
        self.knob_1 = clamp01(self.knob_1)
        self.knob_2 = clamp01(self.knob_2)
        self.knob_3 = clamp01(self.knob_3)
        self.knob_4 = clamp01(self.knob_4)
        self.knob_5 = clamp01(self.knob_5)
        self.active_mode = int(self.active_mode) % MODE_COUNT

    def set_knob(self, index: int, value: float) -> None:
        """Set knob number 1..5 from any input source."""
        if index not in (1, 2, 3, 4, 5):
            raise ValueError(f"Unknown knob index {index}; expected 1..5")
        setattr(self, f"knob_{index}", clamp01(value))

    def adjust_knob(self, index: int, delta: float) -> None:
        """Adjust knob number 1..5 by a signed normalized amount."""
        self.set_knob(index, getattr(self, f"knob_{index}") + float(delta))

    def get_knob(self, index: int) -> float:
        if index not in (1, 2, 3, 4, 5):
            raise ValueError(f"Unknown knob index {index}; expected 1..5")
        return float(getattr(self, f"knob_{index}"))

    def set_mode(self, mode: int) -> None:
        self.active_mode = int(mode) % MODE_COUNT

    def cycle_mode(self, step: int = 1) -> None:
        self.set_mode(self.active_mode + int(step))
