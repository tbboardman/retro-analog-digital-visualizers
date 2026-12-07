"""Hardware-independent control state for the Lissajous oscilloscope.

Every knob is plain normalized state in [0.0, 1.0]. The pygame HUD writes it
today; GPIO rotary-encoder handlers can write the same API later without
touching rendering or audio code. The mapping helpers below turn normalized
knob values into physical units so every consumer agrees on the curves.
"""

from __future__ import annotations

from dataclasses import dataclass

KNOB_COUNT = 12
COLOR_MODE_COUNT = 3   # 0 = SOLID, 1 = GRADIENT, 2 = AUDIO SHIFT

FREQ_MIN_HZ = 40.0
FREQ_MAX_HZ = 4000.0
Q_MIN = 0.5            # wide: several harmonics pass -> knotted figures
Q_MAX = 30.0           # narrow: a single partial -> clean ellipse


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def freq_hz(knob: float) -> float:
    """Log dial: 0 -> 40 Hz, 0.5 -> 400 Hz, 1 -> 4 kHz."""
    return FREQ_MIN_HZ * (FREQ_MAX_HZ / FREQ_MIN_HZ) ** clamp01(knob)


def filter_q(knob: float) -> float:
    """Log dial: 0 -> Q 0.5 (wide), 1 -> Q 30 (narrow)."""
    return Q_MIN * (Q_MAX / Q_MIN) ** clamp01(knob)


def phase_deg(knob: float) -> float:
    """Quadrature rotation applied to the right channel: 0 -> 0 deg, 1 -> 90 deg."""
    return 90.0 * clamp01(knob)


@dataclass
class ControlState:
    """Normalized user-controllable oscilloscope state.

    knob_1: bandpass center frequency, 40-4000 Hz log ("Freq")
    knob_2: bandpass Q, wide multi-harmonic <-> narrow single note ("Filter Q")
    knob_3: stereo spread / 90 deg quadrature rotation ("Phase/Width")
    knob_4: X-Y beam deflection scale ("Amp")
    knob_5: razor beam core <-> soft phosphor bloom + grain ("Beam Focus")
    knob_6: phosphor afterglow trail decay ("Persistence")
    knob_7: envelope, AGC and filter-sweep smoothing ("Smooth")
    knob_8: master CRT brightness ("Dim")
    knob_9: color panel Color A hue ("Hue A")
    knob_10: color panel Color A saturation ("Sat A")
    knob_11: color panel Color B hue ("Hue B")
    knob_12: color panel Color B saturation ("Sat B")
    color_mode: palette blending 0=SOLID, 1=GRADIENT, 2=AUDIO SHIFT
    """

    knob_1: float = 0.50
    knob_2: float = 0.45
    knob_3: float = 0.60
    knob_4: float = 0.65
    knob_5: float = 0.60
    knob_6: float = 0.55
    knob_7: float = 0.35
    knob_8: float = 1.00
    knob_9: float = 0.36
    knob_10: float = 0.85
    knob_11: float = 0.52
    knob_12: float = 0.75
    color_mode: int = 1

    def __post_init__(self) -> None:
        for i in range(1, KNOB_COUNT + 1):
            setattr(self, f"knob_{i}", clamp01(getattr(self, f"knob_{i}")))
        self.color_mode = int(self.color_mode) % COLOR_MODE_COUNT

    def set_knob(self, index: int, value: float) -> None:
        """Set knob number 1..12 from any input source."""
        if index not in range(1, KNOB_COUNT + 1):
            raise ValueError(f"Unknown knob index {index}; expected 1..{KNOB_COUNT}")
        setattr(self, f"knob_{index}", clamp01(value))

    def adjust_knob(self, index: int, delta: float) -> None:
        """Adjust knob number 1..12 by a signed normalized amount."""
        self.set_knob(index, self.get_knob(index) + float(delta))

    def get_knob(self, index: int) -> float:
        if index not in range(1, KNOB_COUNT + 1):
            raise ValueError(f"Unknown knob index {index}; expected 1..{KNOB_COUNT}")
        return float(getattr(self, f"knob_{index}"))

    def cycle_color_mode(self, step: int = 1) -> None:
        self.color_mode = (self.color_mode + int(step)) % COLOR_MODE_COUNT

    @property
    def center_hz(self) -> float:
        return freq_hz(self.knob_1)

    @property
    def q(self) -> float:
        return filter_q(self.knob_2)

    @property
    def phase_deg(self) -> float:
        return phase_deg(self.knob_3)
