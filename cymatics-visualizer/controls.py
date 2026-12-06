"""Hardware-independent control state for the visualizer.

The values in this module are intentionally plain normalized state.  The
pygame HUD writes them today; GPIO rotary-encoder handlers can write the same
API later without touching rendering or audio code.
"""

from __future__ import annotations

from dataclasses import dataclass


MODE_COUNT = 3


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
    knob_9: color panel Color A hue ("Hue A")
    knob_10: color panel Color A saturation ("Sat A")
    knob_11: color panel Color B hue ("Hue B")
    knob_12: color panel Color B saturation ("Sat B")
    color_mode: palette blending 0=SOLID, 1=GRADIENT, 2=AUDIO SHIFT
    color_link: overlay palette link 0=MONO (overlays share base palette),
        1=overlays render flat in Color B
    active_mode: visual mode index, 0-2 (displayed as Modes 1-3)
    """

    knob_1: float = 0.00
    knob_2: float = 0.50
    knob_3: float = 0.80
    knob_4: float = 0.30
    knob_5: float = 1.00
    knob_6: float = 0.40
    knob_7: float = 0.55
    knob_8: float = 0.50
    knob_9: float = 0.07
    knob_10: float = 0.95
    knob_11: float = 0.55
    knob_12: float = 0.80
    color_mode: int = 1
    color_link: int = 0
    active_mode: int = 0

    def __post_init__(self) -> None:
        for i in range(1, 13):
            setattr(self, f"knob_{i}", clamp01(getattr(self, f"knob_{i}")))
        self.color_mode = int(self.color_mode) % 3
        self.color_link = int(self.color_link) % 2
        self.active_mode = int(self.active_mode) % MODE_COUNT

    def set_knob(self, index: int, value: float) -> None:
        """Set knob number 1..12 from any input source."""
        if index not in range(1, 13):
            raise ValueError(f"Unknown knob index {index}; expected 1..12")
        setattr(self, f"knob_{index}", clamp01(value))

    def adjust_knob(self, index: int, delta: float) -> None:
        """Adjust knob number 1..12 by a signed normalized amount."""
        self.set_knob(index, getattr(self, f"knob_{index}") + float(delta))

    def get_knob(self, index: int) -> float:
        if index not in range(1, 13):
            raise ValueError(f"Unknown knob index {index}; expected 1..12")
        return float(getattr(self, f"knob_{index}"))

    def set_mode(self, mode: int) -> None:
        self.active_mode = int(mode) % MODE_COUNT

    def cycle_mode(self, step: int = 1) -> None:
        self.set_mode(self.active_mode + int(step))

    def cycle_color_mode(self, step: int = 1) -> None:
        self.color_mode = (self.color_mode + int(step)) % 3

    def toggle_color_link(self) -> None:
        self.color_link = (self.color_link + 1) % 2
