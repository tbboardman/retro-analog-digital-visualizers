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
    knob_2: plate drive frequency dial 40-4000 Hz ("Freq")
    knob_3: Chladni field gain ("Chladni")
    knob_4: audio response smoothing ("Smooth")
    knob_5: plate brightness dimmer ("Dim")
    knob_6: harmonic-overtone field gain ("Harmonic")
    knob_7: nodal ribbon thickness/intensity ("Amp")
    knob_8: ribbon edge texture crisp <-> film grain ("Sharp")
    active_mode: visual mode index, currently 0 through 4
    """

    knob_1: float = 0.00
    knob_2: float = 0.50
    knob_3: float = 0.80
    knob_4: float = 0.30
    knob_5: float = 1.00
    knob_6: float = 0.40
    knob_7: float = 0.55
    knob_8: float = 0.50
    active_mode: int = 1

    def __post_init__(self) -> None:
        self.knob_1 = clamp01(self.knob_1)
        self.knob_2 = clamp01(self.knob_2)
        self.knob_3 = clamp01(self.knob_3)
        self.knob_4 = clamp01(self.knob_4)
        self.knob_5 = clamp01(self.knob_5)
        self.knob_6 = clamp01(self.knob_6)
        self.knob_7 = clamp01(self.knob_7)
        self.knob_8 = clamp01(self.knob_8)
        self.active_mode = int(self.active_mode) % MODE_COUNT

    def set_knob(self, index: int, value: float) -> None:
        """Set knob number 1..8 from any input source."""
        if index not in range(1, 9):
            raise ValueError(f"Unknown knob index {index}; expected 1..8")
        setattr(self, f"knob_{index}", clamp01(value))

    def adjust_knob(self, index: int, delta: float) -> None:
        """Adjust knob number 1..8 by a signed normalized amount."""
        self.set_knob(index, getattr(self, f"knob_{index}") + float(delta))

    def get_knob(self, index: int) -> float:
        if index not in range(1, 9):
            raise ValueError(f"Unknown knob index {index}; expected 1..8")
        return float(getattr(self, f"knob_{index}"))

    def set_mode(self, mode: int) -> None:
        self.active_mode = int(mode) % MODE_COUNT

    def cycle_mode(self, step: int = 1) -> None:
        self.set_mode(self.active_mode + int(step))
