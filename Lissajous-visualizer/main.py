"""Resizable pygame + ModernGL filtered Lissajous oscilloscope.

The square render region (600x600 minimum) sits centered in the window,
flanked on the left by a stacked EQ spectrum strip + Color & Gradient panel
and on the right by the synth knob rail. F11 toggles fullscreen; H cycles
UI visibility (status + panels -> panels only -> visualizer only); T toggles
the synthetic stereo test tone.
"""

from __future__ import annotations

import colorsys
import math
import random
import sys
from pathlib import Path

import moderngl
import numpy as np
import pygame

from audio_engine import AudioEngine, AudioFeatures, POINT_COUNT, SPECTRUM_BINS
from controls import ControlState, filter_q, freq_hz, phase_deg

VIEW_SIZE = 600          # square render region; also the minimum
RAIL_W = 240             # fixed-width control rail on the right (2 columns)
EQ_W = 384               # EQ meter strip pinned to the square's left edge
EQ_PAD = 10              # padding inside the EQ strip
CP_W = EQ_W              # color panel shares the EQ strip's width
CP_H = 300               # color panel height beneath the EQ strip
FPS = 60
SS = 2                   # supersample factor for panel drawing
ROOT = Path(__file__).resolve().parent

VERTEX_SHADER = """
#version 330 core
in vec2 in_pos;
out vec2 v_uv;
void main() {
    v_uv = in_pos * 0.5 + 0.5;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

OVERLAY_FRAGMENT_SHADER = """
#version 330 core
uniform sampler2D u_tex;
in vec2 v_uv;
out vec4 f_color;
void main() {
    f_color = texture(u_tex, v_uv);
}
"""


# ---------------------------------------------------------------------------
# Shared panel chrome: brushed-metal backing, fluted knobs, inset wells and
# push-buttons. Used by both the right control rail and the left color panel.
# ---------------------------------------------------------------------------

def build_rail_bg(sw: int, sh: int, seed: int = 20261203) -> pygame.Surface:
    """Brushed dark-metal panel: horizontal grain plus a soft vertical sheen."""
    bg = pygame.Surface((sw, sh))
    rng = random.Random(seed)
    for y in range(sh):
        v = 30 + int(10 * math.sin(math.pi * y / sh)) + rng.randint(-5, 5)
        pygame.draw.line(bg, (v, v + 3, v + 6), (0, y), (sw, y))
    for _ in range(max(8, sh // 10)):
        y = rng.randrange(sh)
        v = 30 + rng.randint(-12, 16)
        pygame.draw.line(bg, (v, v + 3, v + 7), (0, y), (sw, y))
    sheen = pygame.Surface((sw, sh), pygame.SRCALPHA)
    for x in range(sw):
        t = abs(x - sw * 0.45) / (sw * 0.55)
        pygame.draw.line(sheen, (0, 0, 0, int(70 * t * t)), (x, 0), (x, sh))
    bg.blit(sheen, (0, 0))
    return bg


def build_knob_base(r: int) -> pygame.Surface:
    """Static knob layers: drop shadow, tick arc, charcoal fluted cap."""
    pad = int(18 * SS)
    size = 2 * (r + pad)
    base = pygame.Surface((size, size), pygame.SRCALPHA)
    cx = cy = r + pad

    # Soft drop shadow: a few expanding translucent discs offset downward.
    for grow, alpha in ((1.24, 12), (1.14, 22), (1.06, 42)):
        pygame.draw.circle(
            base,
            (0, 0, 0, alpha),
            (cx + 1 * SS, cy + 5 * SS),
            int(r * grow),
        )

    # Radial tick marks: 11 ticks over a 270-degree arc (-135 to +135 deg).
    for i in range(11):
        a = math.radians(225.0 - i * 27.0)
        c, sn = math.cos(a), math.sin(a)
        center_tick = i == 5
        color = (196, 204, 212) if center_tick else (150, 158, 166)
        tick_w = max(1, int(2 * SS)) if center_tick else max(1, int(1.5 * SS))
        start = (cx + c * r * 1.10, cy - sn * r * 1.10)
        end = (cx + c * r * 1.22, cy - sn * r * 1.22)
        pygame.draw.line(base, color, start, end, tick_w)

    # Charcoal cap with knurled/fluted rim.
    pygame.draw.circle(base, (12, 13, 15), (cx, cy), r)
    pygame.draw.circle(base, (28, 30, 34), (cx, cy), r - 1 * SS)
    for i in range(56):
        a = i * math.tau / 56
        c, sn = math.cos(a), math.sin(a)
        inner = (cx + c * r * 0.86, cy + sn * r * 0.86)
        outer = (cx + c * r * 0.985, cy + sn * r * 0.985)
        shade = (14, 15, 18) if i % 2 == 0 else (38, 41, 46)
        pygame.draw.line(base, shade, inner, outer, max(1, int(1.4 * SS)))

    # Subtle top-left rim highlight and a faint opposing low-light.
    rect_hi = pygame.Rect(0, 0, int(r * 1.86), int(r * 1.86))
    rect_hi.center = (cx, cy)
    pygame.draw.arc(
        base, (96, 104, 116), rect_hi,
        math.pi * 1.02, math.pi * 1.48, max(2, int(3 * SS)),
    )
    rect_lo = pygame.Rect(0, 0, int(r * 1.80), int(r * 1.80))
    rect_lo.center = (cx, cy)
    pygame.draw.arc(
        base, (44, 48, 56), rect_lo,
        math.pi * 0.05, math.pi * 0.48, max(1, int(3 * SS)),
    )
    pygame.draw.circle(base, (24, 26, 30), (cx, cy), int(r * 0.64))
    return base


def draw_inset(s: pygame.Surface, well: pygame.Rect, face: pygame.Rect) -> None:
    """Recessed dark well with a white face set inside it."""
    pygame.draw.rect(s, (8, 9, 11), well, border_radius=3 * SS)
    pygame.draw.line(s, (4, 5, 7), well.topleft, well.topright, 2 * SS)
    pygame.draw.line(s, (4, 5, 7), well.topleft, well.bottomleft, 2 * SS)
    pygame.draw.line(
        s, (96, 106, 118), well.bottomleft, well.bottomright, max(1, SS)
    )
    pygame.draw.line(
        s, (96, 106, 118), well.topright, well.bottomright, max(1, SS)
    )
    pygame.draw.rect(s, (238, 240, 242), face, border_radius=3 * SS)
    pygame.draw.rect(
        s, (150, 154, 160), face, max(1, SS), border_radius=3 * SS
    )


def draw_push_button(s: pygame.Surface, face: pygame.Rect, label: str,
                     font: pygame.font.Font, text_dx: int = 0) -> None:
    """Raised black push-button shared by the rail and color panel."""
    pygame.draw.rect(
        s, (0, 0, 0, 110), face.move(2 * SS, 3 * SS), border_radius=4 * SS
    )
    pygame.draw.rect(s, (18, 20, 24), face, border_radius=4 * SS)
    pygame.draw.line(s, (82, 88, 98), face.topleft, face.topright, 2 * SS)
    pygame.draw.line(s, (82, 88, 98), face.topleft, face.bottomleft, 2 * SS)
    pygame.draw.line(
        s, (6, 7, 9), face.bottomleft, face.bottomright, 2 * SS
    )
    pygame.draw.line(
        s, (6, 7, 9), face.topright, face.bottomright, 2 * SS
    )
    text = font.render(label, True, (240, 244, 248))
    s.blit(text, text.get_rect(center=(face.centerx + text_dx, face.centery)))


def build_color_wheel(d: int) -> pygame.Surface:
    """HSV picker disc: hue around the circumference (red at 3 o'clock,
    sweeping counter-clockwise), saturation rising from center to rim.
    Precomputed once per resize with numpy; only the indicator moves."""
    xx, yy = np.meshgrid(
        np.arange(d, dtype=np.float32), np.arange(d, dtype=np.float32),
        indexing="ij",
    )
    c = (d - 1) / 2.0
    dx = (xx - c) / (d * 0.5)
    dy = (c - yy) / (d * 0.5)          # window y grows downward
    r = np.sqrt(dx * dx + dy * dy)
    hue = np.mod(np.arctan2(dy, dx) / math.tau, 1.0)
    sat = np.clip(r, 0.0, 1.0)
    val = np.float32(0.92)

    i = np.mod((hue * 6.0).astype(np.int32), 6)
    f = hue * 6.0 - np.floor(hue * 6.0)
    p = val * (1.0 - sat)
    q = val * (1.0 - f * sat)
    t = val * (1.0 - (1.0 - f) * sat)
    ones = np.full_like(f, val)
    choices = np.stack([
        np.stack([ones, t, p], -1),
        np.stack([q, ones, p], -1),
        np.stack([p, ones, t], -1),
        np.stack([p, q, ones], -1),
        np.stack([t, p, ones], -1),
        np.stack([ones, p, q], -1),
    ])                                                  # (6, d, d, 3)
    rows = np.arange(d)[:, None]
    cols = np.arange(d)[None, :]
    rgb = choices[i, rows, cols]                        # (d, d, 3)
    alpha = np.clip((1.0 - r) * d * 0.5, 0.0, 1.0) * 255.0

    surf = pygame.Surface((d, d), pygame.SRCALPHA)
    pygame.surfarray.pixels3d(surf)[:] = (rgb * 255).astype(np.uint8)
    pygame.surfarray.pixels_alpha(surf)[:] = alpha.astype(np.uint8)
    return surf


def draw_knob(
    surface: pygame.Surface,
    base: pygame.Surface,
    r: int,
    tick_outer: int,
    cx: int,
    cy: int,
    value: float,
    active: bool,
    font_label: pygame.font.Font,
    font_value: pygame.font.Font,
    label: str,
    readout: str,
) -> None:
    pad = int(18 * SS)
    surface.blit(base, (cx - r - pad, cy - r - pad))
    if active:
        pygame.draw.circle(
            surface, (95, 235, 255), (cx, cy), r + 2 * SS, 2 * SS
        )

    # White pointer notch on the cap.
    angle = math.radians(225.0 - 270.0 * value)
    c, sn = math.cos(angle), math.sin(angle)
    notch_start = (cx + c * r * 0.50, cy - sn * r * 0.50)
    notch_end = (cx + c * r * 0.86, cy - sn * r * 0.86)
    pygame.draw.line(
        surface, (236, 240, 244), notch_start, notch_end, 3 * SS
    )
    pygame.draw.circle(
        surface,
        (236, 240, 244),
        (int(notch_end[0]), int(notch_end[1])),
        int(2.5 * SS),
    )

    value_text = font_value.render(readout, True, (168, 180, 192))
    surface.blit(
        value_text, value_text.get_rect(center=(cx, cy + r * 0.30))
    )
    label_text = font_label.render(label, True, (238, 242, 246))
    surface.blit(
        label_text,
        label_text.get_rect(center=(cx, cy + tick_outer + 12 * SS)),
    )




class EQPanel:
    """LED-style spectrum meter strip pinned to the square's left edge.

    One vertical column per log-spaced band, low frequencies on the left. The
    fill runs a green -> red gradient bottom-to-top like a hardware meter,
    with a peak-hold marker that snaps up and drifts down. Rendered at SS x
    resolution into a texture like the knob rail.
    """

    HOLD_S = 0.9       # seconds a peak marker stays pinned
    FALL_S = 0.35      # per-second decay once the hold expires

    def __init__(self) -> None:
        self.w = 0
        self.h = 0
        self.surface: pygame.Surface | None = None
        self._panel: pygame.Surface | None = None
        self._lit: pygame.Surface | None = None
        self._dim: pygame.Surface | None = None
        self.pad = 0
        self.col_w = 0
        self.bar_w = 0
        self.inner_h = 0
        self.peaks = np.zeros(SPECTRUM_BINS, dtype=np.float32)
        self.holds = np.zeros(SPECTRUM_BINS, dtype=np.float32)

    def ensure_size(self, w: int, h: int) -> None:
        if (w, h) == (self.w, self.h):
            return
        self.w, self.h = w, h
        sw, sh = w * SS, h * SS
        self.surface = pygame.Surface((sw, sh), pygame.SRCALPHA)

        self.pad = 4 * SS
        self.inner_h = sh - 2 * self.pad
        self.col_w = (sw - 2 * self.pad) // SPECTRUM_BINS
        gap = max(SS, self.col_w // 4)
        self.bar_w = self.col_w - gap

        # Translucent dark backing so the strip reads as console chrome.
        self._panel = pygame.Surface((sw, sh), pygame.SRCALPHA)
        pygame.draw.rect(
            self._panel, (6, 10, 18, 170), self._panel.get_rect(),
            border_radius=6 * SS,
        )
        pygame.draw.rect(
            self._panel, (70, 84, 104, 110), self._panel.get_rect(),
            max(1, SS), border_radius=6 * SS,
        )

        # Cached columns: lit green->red gradient (bottom to top) and a dim
        # "off" ghost of the same cells, segmented like discrete LEDs.
        self._lit = pygame.Surface((self.bar_w, self.inner_h), pygame.SRCALPHA)
        self._dim = pygame.Surface((self.bar_w, self.inner_h), pygame.SRCALPHA)
        green = (64, 225, 95)
        amber = (245, 215, 70)
        red = (235, 64, 55)
        seg_h = 7 * SS
        for y in range(self.inner_h):
            t = 1.0 - y / max(1, self.inner_h - 1)   # 0 at bottom -> 1 at top
            if t < 0.55:
                f = t / 0.55
                rgb = tuple(int(green[c] + (amber[c] - green[c]) * f) for c in range(3))
            else:
                f = (t - 0.55) / 0.45
                rgb = tuple(int(amber[c] + (red[c] - amber[c]) * f) for c in range(3))
            dim = tuple(int(c * 0.16) for c in rgb)
            if y % seg_h == 0:
                continue  # LED segment gap stays empty in both strips
            pygame.draw.line(self._lit, rgb, (0, y), (self.bar_w, y))
            pygame.draw.line(self._dim, dim, (0, y), (self.bar_w, y))

    def render(
        self,
        spectrum: tuple[float, ...],
        dt: float,
        band: tuple[float, float] = (0.0, 0.0),
        edges: np.ndarray | None = None,
    ) -> bytes:
        s = self.surface
        s.fill((0, 0, 0, 0))
        s.blit(self._panel, (0, 0))

        lvl = np.asarray(spectrum[:SPECTRUM_BINS], dtype=np.float32)
        if len(lvl) < SPECTRUM_BINS:
            lvl = np.pad(lvl, (0, SPECTRUM_BINS - len(lvl)))
        lvl = np.clip(lvl, 0.0, 1.0)

        # Peak hold: markers jump up instantly, hold briefly, then drift down.
        rising = lvl >= self.peaks
        self.peaks[rising] = lvl[rising]
        self.holds[rising] = self.HOLD_S
        self.holds[~rising] -= dt
        falling = (~rising) & (self.holds <= 0.0)
        self.peaks[falling] = np.maximum(
            lvl[falling], self.peaks[falling] - self.FALL_S * dt
        )

        for i, v in enumerate(lvl):
            # Bin 0 (lowest frequency) is the leftmost column.
            x = self.pad + i * self.col_w
            s.blit(self._dim, (x, self.pad))
            fh = int(self.inner_h * v)
            if fh > 0:
                src_y = self.inner_h - fh
                s.blit(
                    self._lit, (x, self.pad + src_y),
                    (0, src_y, self.bar_w, fh),
                )
            py = int(self.inner_h * self.peaks[i])
            if py > 0:
                pygame.draw.rect(
                    s, (240, 246, 250),
                    (x, self.pad + self.inner_h - py - SS, self.bar_w, 2 * SS),
                )

        # Bandpass window: a translucent cyan box over the columns the
        # filter passes, positioned on the strip's log-frequency axis.
        if edges is not None and band[1] > band[0] > 0.0:
            log_lo, log_hi = math.log(edges[0]), math.log(edges[-1])
            span = self.col_w * SPECTRUM_BINS

            def fx(hz: float) -> int:
                t = (math.log(max(hz, 1e-3)) - log_lo) / (log_hi - log_lo)
                return self.pad + int(span * min(1.0, max(0.0, t)))

            x0, x1 = fx(band[0]), fx(band[1])
            x1 = max(x1, x0 + 2 * SS)
            box = pygame.Rect(x0, self.pad, x1 - x0, self.inner_h)
            shade = pygame.Surface(box.size, pygame.SRCALPHA)
            shade.fill((95, 235, 255, 46))
            s.blit(shade, box.topleft)
            pygame.draw.rect(s, (95, 235, 255, 200), box, max(1, SS))

        return pygame.image.tostring(s, "RGBA", True)




class StatusOverlay:
    """In-view status text (source/filter/agc/fps). Shown by H state 0."""

    def __init__(self) -> None:
        self.size = 0
        self.surface: pygame.Surface | None = None
        self.font_small = None
        self.font_tiny = None

    def ensure_size(self, side: int) -> None:
        if self.size == side:
            return
        self.size = side
        self.surface = pygame.Surface((side, side), pygame.SRCALPHA)
        k = max(1, round(side / VIEW_SIZE))
        self.font_small = pygame.font.SysFont("consolas,menlo,monospace", 13 * k)
        self.font_tiny = pygame.font.SysFont("consolas,menlo,monospace", 11 * k)

    def render(self, features: AudioFeatures, fps: float) -> bytes:
        s = self.surface
        side = self.size
        k = side / VIEW_SIZE
        s.fill((0, 0, 0, 0))

        source = "TEST TONE" if features.synthetic else "LOOPBACK"
        if not features.synthetic and not features.capture_available:
            source = "NO LOOPBACK"
        status = (
            f"{source}  bp {features.center_hz:6.0f} Hz  Q {features.q:4.1f}  "
            f"band {features.band_level:.2f}  agc x{features.auto_gain:.0f}  "
            f"{fps:3.0f} fps"
        )
        status_bg = pygame.Rect(int(12 * k), int(10 * k), int(500 * k), int(24 * k))
        pygame.draw.rect(s, (7, 12, 22, 175), status_bg, border_radius=int(7 * k))
        status_text = self.font_small.render(status, True, (170, 205, 214))
        s.blit(status_text, (int(20 * k), int(14 * k)))

        lo, hi = features.band_edges
        band_text = self.font_tiny.render(
            f"pass {lo:.0f}-{hi:.0f} Hz  {features.periods_shown:.1f} periods",
            True, (108, 141, 154),
        )
        s.blit(
            band_text,
            (side - band_text.get_width() - int(14 * k), side - int(32 * k)),
        )
        return pygame.image.tostring(s, "RGBA", True)


class KnobPanel:
    """Always-visible synth knob rail rendered outside the square viewport.

    Drawn at SS x resolution into a texture; the GPU downsamples it into the
    rail viewport so edges come out clean. Static knob layers are prerendered
    once per resize; only the pointer notch and text change per frame. The
    top row is a TEST TONE push-button with a status LED.
    """

    LABELS = {
        1: "Freq", 2: "Filter Q", 3: "Phase/Width", 4: "Amp",
        5: "Beam Focus", 6: "Persistence", 7: "Smooth", 8: "Dim",
    }
    # (column, row): left column shapes the signal (filter -> stereo -> size),
    # right column shapes the beam and CRT.
    LAYOUT = {
        1: (0, 0), 2: (0, 1), 3: (0, 2), 4: (0, 3),
        5: (1, 0), 6: (1, 1), 7: (1, 2), 8: (1, 3),
    }
    ROWS = 4
    DOUBLE_CLICK_MS = 350

    def __init__(self, controls: ControlState, toggle_tone, tone_on) -> None:
        self.controls = controls
        self.toggle_tone = toggle_tone
        self.tone_on = tone_on
        self.dragging_knob: int | None = None
        self._drag_start_y = 0
        self._drag_start_value = 0.0
        self._last_click_knob = 0
        self._last_click_at = 0
        self.w = 0
        self.h = 0
        self.surface: pygame.Surface | None = None
        self._knob_base: pygame.Surface | None = None

    def ensure_size(self, w: int, h: int) -> None:
        if (self.w, self.h) == (w, h):
            return
        self.w, self.h = w, h
        sw, sh = w * SS, h * SS
        self.surface = pygame.Surface((sw, sh), pygame.SRCALPHA)
        self.font_label = pygame.font.SysFont("arial", 12 * SS)
        self.font_value = pygame.font.SysFont("arial", 9 * SS)
        self.font_btn = pygame.font.SysFont("arial", 14 * SS, bold=True)

        margin = 14 * SS
        self.tone_face = pygame.Rect(margin, 32 * SS, sw - 2 * margin, 40 * SS)

        top = 96 * SS
        bottom = sh - 12 * SS
        self.block = (bottom - top) / float(self.ROWS)
        self.knob_r = int(min(sw * 0.16, self.block * 0.28))
        col_x = (int(sw * 0.27), int(sw * 0.73))
        self.knob_pos = {
            index: (col_x[col], int(top + self.block * (row + 0.5)))
            for index, (col, row) in self.LAYOUT.items()
        }
        self.tick_outer = self.knob_r + int(14 * SS)
        self._rail_bg = build_rail_bg(sw, sh)
        self._knob_base = build_knob_base(self.knob_r)

    def knob_at(self, pos: tuple[int, int]) -> int:
        x, y = pos[0] * SS, pos[1] * SS
        for index, (cx, cy) in self.knob_pos.items():
            if math.hypot(x - cx, y - cy) <= self.tick_outer + 6 * SS:
                return index
        return 0

    def mouse_down(self, pos: tuple[int, int]) -> bool:
        index = self.knob_at(pos)
        if index:
            now = pygame.time.get_ticks()
            if (
                index == self._last_click_knob
                and now - self._last_click_at <= self.DOUBLE_CLICK_MS
            ):
                self.controls.set_knob(index, 0.5)
                self._last_click_knob = 0
                return True
            self._last_click_knob = index
            self._last_click_at = now
            self.dragging_knob = index
            self._drag_start_y = pos[1] * SS
            self._drag_start_value = self.controls.get_knob(index)
            return True
        if self.tone_face.collidepoint(pos[0] * SS, pos[1] * SS):
            self.toggle_tone()
            return True
        return False

    def mouse_move(self, pos: tuple[int, int]) -> bool:
        if self.dragging_knob is None:
            return False
        fine = 6 if pygame.key.get_mods() & pygame.KMOD_SHIFT else 1
        delta = (self._drag_start_y - pos[1] * SS) / (150.0 * SS * fine)
        self.controls.set_knob(self.dragging_knob, self._drag_start_value + delta)
        return True

    def wheel(self, pos: tuple[int, int], amount: float) -> bool:
        index = self.knob_at(pos)
        if not index:
            return False
        step = 0.006 if pygame.key.get_mods() & pygame.KMOD_SHIFT else 0.03
        self.controls.adjust_knob(index, amount * step)
        return True

    def mouse_up(self) -> None:
        self.dragging_knob = None

    def _readout(self, index: int, value: float) -> str:
        if index == 1:
            hz = freq_hz(value)
            return f"{hz / 1000.0:.2f} kHz" if hz >= 1000.0 else f"{hz:.0f} Hz"
        if index == 2:
            return f"Q {filter_q(value):.1f}"
        if index == 3:
            return f"{phase_deg(value):.0f}\u00b0"
        return f"{value:.2f}"

    def render(self) -> bytes:
        s = self.surface
        s.blit(self._rail_bg, (0, 0))
        pygame.draw.line(s, (70, 82, 96, 200), (1, 0), (1, self.h * SS), 2 * SS)

        draw_push_button(s, self.tone_face, "TEST TONE", self.font_btn,
                         text_dx=-10 * SS)
        led_c = (self.tone_face.right - 20 * SS, self.tone_face.centery)
        on = bool(self.tone_on())
        pygame.draw.circle(s, (10, 12, 14), led_c, 7 * SS)
        pygame.draw.circle(s, (255, 170, 60) if on else (58, 64, 70), led_c, 5 * SS)
        if on:
            pygame.draw.circle(s, (255, 230, 190), led_c, 2 * SS)

        for index in self.LABELS:
            cx, cy = self.knob_pos[index]
            value = self.controls.get_knob(index)
            draw_knob(
                s, self._knob_base, self.knob_r, self.tick_outer,
                cx, cy, value, self.dragging_knob == index,
                self.font_label, self.font_value, self.LABELS[index],
                self._readout(index, value),
            )
        return pygame.image.tostring(s, "RGBA", True)


class ColorPanel:
    """Synth-style Color & Gradient section pinned beneath the EQ strip.

    Two HSV wheels pick Color A (beam core) and Color B (phosphor halo):
    angle sets hue, distance from center sets saturation. The MODE key cycles
    SOLID (A only) -> GRADIENT (A core, B halo) -> AUDIO SHIFT (A <-> B with
    the filtered band's envelope).
    """

    MODE_NAMES = ("SOLID", "GRADIENT", "AUDIO SHIFT")
    DEFAULTS = {"a": (0.36, 0.85), "b": (0.52, 0.75)}
    KNOBS = {"a": (9, 10), "b": (11, 12)}   # (hue knob, sat knob)
    DOUBLE_CLICK_MS = 350

    def __init__(self, controls: ControlState) -> None:
        self.controls = controls
        self.dragging_wheel: str | None = None
        self._last_click_wheel = ""
        self._last_click_at = 0
        self.w = 0
        self.h = 0
        self.surface: pygame.Surface | None = None
        self._wheel: pygame.Surface | None = None

    def ensure_size(self, w: int, h: int) -> None:
        if (self.w, self.h) == (w, h):
            return
        self.w, self.h = w, h
        sw, sh = w * SS, h * SS
        self.surface = pygame.Surface((sw, sh), pygame.SRCALPHA)
        self.font_title = pygame.font.SysFont("arial", 12 * SS, bold=True)
        self.font_btn = pygame.font.SysFont("arial", 11 * SS, bold=True)
        self.font_label = pygame.font.SysFont("arial", 11 * SS)

        margin = 14 * SS
        self.mode_face = pygame.Rect(margin, 30 * SS, sw - 2 * margin, 34 * SS)
        self.wheel_r = 66 * SS
        wheel_cy = 172 * SS
        self.wheel_center = {
            "a": (int(sw * 0.25), wheel_cy),
            "b": (int(sw * 0.75), wheel_cy),
        }
        chip_side = 16 * SS
        chip_y = wheel_cy + self.wheel_r + 16 * SS
        self.chip = {
            which: pygame.Rect(cx - 44 * SS, chip_y, chip_side, chip_side)
            for which, (cx, _) in self.wheel_center.items()
        }
        self._wheel = build_color_wheel(2 * self.wheel_r)
        self._rail_bg = build_rail_bg(sw, sh, seed=77)

    def _color_rgb(self, which: str) -> tuple[int, int, int]:
        hue_knob, sat_knob = self.KNOBS[which]
        r, g, b = colorsys.hsv_to_rgb(
            self.controls.get_knob(hue_knob), self.controls.get_knob(sat_knob), 0.92
        )
        return (int(r * 255), int(g * 255), int(b * 255))

    def wheel_at(self, pos: tuple[int, int]) -> str:
        x, y = pos[0] * SS, pos[1] * SS
        for which, (cx, cy) in self.wheel_center.items():
            if math.hypot(x - cx, y - cy) <= self.wheel_r + 4 * SS:
                return which
        return ""

    def _apply_wheel(self, which: str, pos: tuple[int, int]) -> None:
        cx, cy = self.wheel_center[which]
        dx = pos[0] * SS - cx
        dy = pos[1] * SS - cy
        hue_knob, sat_knob = self.KNOBS[which]
        self.controls.set_knob(hue_knob, math.atan2(-dy, dx) / math.tau % 1.0)
        self.controls.set_knob(sat_knob, min(1.0, math.hypot(dx, dy) / self.wheel_r))

    def mouse_down(self, pos: tuple[int, int]) -> bool:
        which = self.wheel_at(pos)
        if which:
            now = pygame.time.get_ticks()
            if (
                which == self._last_click_wheel
                and now - self._last_click_at <= self.DOUBLE_CLICK_MS
            ):
                hue_knob, sat_knob = self.KNOBS[which]
                self.controls.set_knob(hue_knob, self.DEFAULTS[which][0])
                self.controls.set_knob(sat_knob, self.DEFAULTS[which][1])
                self._last_click_wheel = ""
                return True
            self._last_click_wheel = which
            self._last_click_at = now
            self.dragging_wheel = which
            self._apply_wheel(which, pos)
            return True
        if self.mode_face.collidepoint(pos[0] * SS, pos[1] * SS):
            self.controls.cycle_color_mode()
            return True
        return False

    def mouse_move(self, pos: tuple[int, int]) -> bool:
        if not self.dragging_wheel:
            return False
        self._apply_wheel(self.dragging_wheel, pos)
        return True

    def wheel(self, pos: tuple[int, int], amount: float) -> bool:
        which = self.wheel_at(pos)
        if not which:
            return False
        step = 0.006 if pygame.key.get_mods() & pygame.KMOD_SHIFT else 0.03
        self.controls.adjust_knob(self.KNOBS[which][1], amount * step)
        return True

    def mouse_up(self) -> None:
        self.dragging_wheel = None

    def render(self) -> bytes:
        s = self.surface
        s.blit(self._rail_bg, (0, 0))
        pygame.draw.line(
            s, (70, 82, 96, 200),
            (self.w * SS - 2, 0), (self.w * SS - 2, self.h * SS), 2 * SS,
        )
        title = self.font_title.render("COLOR & GRADIENT", True, (150, 160, 172))
        s.blit(title, (14 * SS, 8 * SS))
        draw_push_button(
            s, self.mode_face,
            "MODE  " + self.MODE_NAMES[self.controls.color_mode], self.font_btn,
        )

        for which, name in (("a", "COLOR A  CORE"), ("b", "COLOR B  HALO")):
            cx, cy = self.wheel_center[which]
            s.blit(self._wheel, (cx - self.wheel_r, cy - self.wheel_r))
            hue_knob, sat_knob = self.KNOBS[which]
            hue = self.controls.get_knob(hue_knob)
            sat = self.controls.get_knob(sat_knob)
            ang = hue * math.tau
            ix = int(cx + math.cos(ang) * sat * self.wheel_r)
            iy = int(cy - math.sin(ang) * sat * self.wheel_r)
            rgb = self._color_rgb(which)
            pygame.draw.circle(s, (10, 12, 14), (ix, iy), 8 * SS)
            pygame.draw.circle(s, (240, 244, 248), (ix, iy), 7 * SS, 2 * SS)
            pygame.draw.circle(s, rgb, (ix, iy), 4 * SS)

            chip = self.chip[which]
            pygame.draw.rect(s, (8, 9, 11), chip.inflate(4 * SS, 4 * SS),
                             border_radius=2 * SS)
            pygame.draw.rect(s, rgb, chip, border_radius=2 * SS)
            label = self.font_label.render(name, True, (238, 242, 246))
            s.blit(label, (chip.right + 8 * SS, chip.y - 1 * SS))
        return pygame.image.tostring(s, "RGBA", True)


def make_fullscreen_triangle(ctx: moderngl.Context, program: moderngl.Program):
    vertices = np.array([-1.0, -1.0, 3.0, -1.0, -1.0, 3.0], dtype=np.float32)
    vbo = ctx.buffer(vertices.tobytes())
    return ctx.vertex_array(program, [(vbo, "2f", "in_pos")])


def set_uniform(program: moderngl.Program, name: str, value) -> None:
    if name in program:
        program[name].value = value


def make_trail(ctx: moderngl.Context, side: int):
    """Ping-pong RGBA16F phosphor accumulators (R = core, G = halo)."""
    texs = [ctx.texture((side, side), 4, dtype="f2") for _ in range(2)]
    for t in texs:
        t.filter = (moderngl.LINEAR, moderngl.LINEAR)
    fbos = [ctx.framebuffer(color_attachments=[t]) for t in texs]
    for f in fbos:
        f.clear(0.0, 0.0, 0.0, 0.0)
    return texs, fbos


def main() -> int:
    pygame.init()
    pygame.display.set_caption(
        "Filtered Lissajous Oscilloscope — H UI, T test tone, F11 fullscreen"
    )
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, 3)
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION, 3)
    pygame.display.gl_set_attribute(
        pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE
    )
    pygame.display.gl_set_attribute(pygame.GL_DOUBLEBUFFER, 1)
    flags = pygame.OPENGL | pygame.DOUBLEBUF | pygame.RESIZABLE
    min_w = VIEW_SIZE + EQ_W + RAIL_W
    pygame.display.set_mode((min_w, VIEW_SIZE), flags)

    ctx = moderngl.create_context()
    scope_src = (ROOT / "shaders" / "lissajous.glsl").read_text(encoding="utf-8")
    scope_program = ctx.program(vertex_shader=VERTEX_SHADER, fragment_shader=scope_src)
    overlay_program = ctx.program(
        vertex_shader=VERTEX_SHADER, fragment_shader=OVERLAY_FRAGMENT_SHADER
    )
    scope_vao = make_fullscreen_triangle(ctx, scope_program)
    overlay_vao = make_fullscreen_triangle(ctx, overlay_program)
    set_uniform(overlay_program, "u_tex", 0)
    set_uniform(scope_program, "u_trail", 0)
    set_uniform(scope_program, "u_points", 1)

    points_tex = ctx.texture((POINT_COUNT, 1), 2, dtype="f4")
    points_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)

    trail_side = VIEW_SIZE
    trail_tex, trail_fbo = make_trail(ctx, trail_side)
    ping = 0

    overlay_tex = ctx.texture((VIEW_SIZE, VIEW_SIZE), 4)
    overlay_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
    overlay_tex_size = VIEW_SIZE
    rail_tex = ctx.texture((RAIL_W * SS, VIEW_SIZE * SS), 4)
    rail_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
    rail_tex_size = (RAIL_W * SS, VIEW_SIZE * SS)
    eq_tex = ctx.texture((EQ_W * SS, VIEW_SIZE * SS), 4)
    eq_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
    eq_tex_size = (EQ_W * SS, VIEW_SIZE * SS)
    cp_tex = ctx.texture((CP_W * SS, CP_H * SS), 4)
    cp_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
    cp_tex_size = (CP_W * SS, CP_H * SS)

    controls = ControlState()
    audio = AudioEngine()
    audio.start()
    hud = StatusOverlay()
    knobs = KnobPanel(
        controls, audio.toggle_test_tone, lambda: audio.test_tone_enabled
    )
    eq_panel = EQPanel()
    color_panel = ColorPanel(controls)

    clock = pygame.time.Clock()
    running = True
    fullscreen = False
    # H cycles: 0 = status + panels, 1 = panels only, 2 = visualizer only
    ui_state = 0
    win_w, win_h = min_w, VIEW_SIZE

    def in_rail(pos, rail_x: int, rail_y: int, rail_h: int) -> bool:
        return rail_x <= pos[0] < rail_x + RAIL_W and rail_y <= pos[1] < rail_y + rail_h

    def in_color_panel(pos, cp_x: int, cp_top: int) -> bool:
        return cp_x <= pos[0] < cp_x + CP_W and cp_top <= pos[1] < cp_top + CP_H

    try:
        while running:
            # Layout: the square is centered in the window; the EQ strip and
            # color panel pin to its left edge and the knob rail to its right.
            panels_on = ui_state < 2
            rail_w = RAIL_W if panels_on else 0
            eq_w = EQ_W if panels_on else 0
            side = min(win_w - rail_w - eq_w, win_h)
            ox = min(
                max(eq_w, (win_w - side) // 2),
                max(eq_w, win_w - side - rail_w),
            )
            oy = (win_h - side) // 2
            rail_x = ox + side
            eq_x = ox - EQ_W
            cp_x = eq_x
            cp_top = win_h - (oy + EQ_PAD + CP_H)   # window-space top edge

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.VIDEORESIZE and not fullscreen:
                    win_w = max(min_w, event.w)
                    win_h = max(VIEW_SIZE, event.h)
                    if (win_w, win_h) != (event.w, event.h):
                        pygame.display.set_mode((win_w, win_h), flags)
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_F11:
                        fullscreen = not fullscreen
                        if fullscreen:
                            pygame.display.set_mode(
                                (0, 0),
                                pygame.FULLSCREEN | pygame.OPENGL | pygame.DOUBLEBUF,
                            )
                            win_w, win_h = pygame.display.get_surface().get_size()
                        else:
                            win_w, win_h = min_w, VIEW_SIZE
                            pygame.display.set_mode((win_w, win_h), flags)
                    elif event.key == pygame.K_h:
                        ui_state = (ui_state + 1) % 3
                    elif event.key == pygame.K_t:
                        audio.toggle_test_tone()
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    if panels_on and in_rail(event.pos, rail_x, oy, side):
                        knobs.mouse_down((event.pos[0] - rail_x, event.pos[1] - oy))
                    elif panels_on and in_color_panel(event.pos, cp_x, cp_top):
                        color_panel.mouse_down(
                            (event.pos[0] - cp_x, event.pos[1] - cp_top)
                        )
                elif event.type == pygame.MOUSEWHEEL and panels_on:
                    pos = pygame.mouse.get_pos()
                    if in_rail(pos, rail_x, oy, side):
                        knobs.wheel((pos[0] - rail_x, pos[1] - oy), event.y)
                    elif in_color_panel(pos, cp_x, cp_top):
                        color_panel.wheel((pos[0] - cp_x, pos[1] - cp_top), event.y)
                elif event.type == pygame.MOUSEMOTION and panels_on:
                    knobs.mouse_move((event.pos[0] - rail_x, event.pos[1] - oy))
                    color_panel.mouse_move((event.pos[0] - cp_x, event.pos[1] - cp_top))
                elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                    knobs.mouse_up()
                    color_panel.mouse_up()

            audio.smoothing = controls.knob_7
            features = audio.update(controls.center_hz, controls.q, controls.phase_deg)
            elapsed = pygame.time.get_ticks() / 1000.0
            dt = min(clock.get_time() / 1000.0, 0.05)

            pts = features.points
            points_tex.write(np.ascontiguousarray(pts, dtype=np.float32).tobytes())
            seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
            mean_len = float(np.mean(seg)) if len(seg) else 0.0
            # Persistence: per-frame phosphor retention, frame-rate independent.
            retain = 0.45 + 0.535 * controls.knob_6
            decay = retain ** (max(dt, 1.0 / 240.0) * 60.0)
            col_a = colorsys.hsv_to_rgb(controls.knob_9, controls.knob_10, 0.92)
            col_b = colorsys.hsv_to_rgb(controls.knob_11, controls.knob_12, 0.92)

            for name, value in (
                ("u_resolution", (float(side), float(side))),
                ("u_time", elapsed),
                ("u_count", POINT_COUNT),
                ("u_amp", float(np.clip(controls.knob_4 * features.amp_mod, 0.0, 1.3))),
                ("u_focus", controls.knob_5),
                ("u_decay", decay),
                ("u_overdraw", max(1.0, features.periods_shown / 1.5)),
                ("u_mean_len", mean_len),
                ("u_dim", controls.knob_8),
                ("u_col_a", col_a),
                ("u_col_b", col_b),
                ("u_col_mode", controls.color_mode),
                ("u_level", features.band_level),
            ):
                set_uniform(scope_program, name, value)

            # Pass 0: beam + decayed previous frame into the other trail FBO.
            if trail_side != side:
                for t in trail_tex:
                    t.release()
                for f in trail_fbo:
                    f.release()
                trail_side = side
                trail_tex, trail_fbo = make_trail(ctx, side)
            trail_fbo[ping ^ 1].use()
            ctx.viewport = (0, 0, side, side)
            trail_tex[ping].use(location=0)
            points_tex.use(location=1)
            set_uniform(scope_program, "u_pass", 0)
            scope_vao.render(moderngl.TRIANGLES)
            ping ^= 1

            # Pass 1: color + CRT composite into the square viewport.
            ctx.screen.use()
            ctx.clear(0.005, 0.008, 0.012, 1.0)
            ctx.viewport = (ox, oy, side, side)
            trail_tex[ping].use(location=0)
            set_uniform(scope_program, "u_pass", 1)
            scope_vao.render(moderngl.TRIANGLES)

            ctx.enable(moderngl.BLEND)
            if ui_state == 0:
                if side != overlay_tex_size:
                    overlay_tex.release()
                    overlay_tex = ctx.texture((side, side), 4)
                    overlay_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
                    overlay_tex_size = side
                hud.ensure_size(side)
                overlay_tex.write(hud.render(features, clock.get_fps()))
                overlay_tex.use(location=0)
                overlay_vao.render(moderngl.TRIANGLES)

            if panels_on:
                ctx.viewport = (rail_x, oy, RAIL_W, side)
                wanted_rail = (RAIL_W * SS, side * SS)
                if wanted_rail != rail_tex_size:
                    rail_tex.release()
                    rail_tex = ctx.texture(wanted_rail, 4)
                    rail_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
                    rail_tex_size = wanted_rail
                knobs.ensure_size(RAIL_W, side)
                rail_tex.write(knobs.render())
                rail_tex.use(location=0)
                overlay_vao.render(moderngl.TRIANGLES)

                eq_h = max(80, side // 5)
                if eq_x >= 0:
                    ctx.viewport = (eq_x, oy + CP_H + 2 * EQ_PAD, EQ_W, eq_h)
                    wanted_eq = (EQ_W * SS, eq_h * SS)
                    if wanted_eq != eq_tex_size:
                        eq_tex.release()
                        eq_tex = ctx.texture(wanted_eq, 4)
                        eq_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
                        eq_tex_size = wanted_eq
                    eq_panel.ensure_size(EQ_W, eq_h)
                    eq_tex.write(eq_panel.render(
                        features.spectrum, dt, features.band_edges,
                        audio.spectrum_edges,
                    ))
                    eq_tex.use(location=0)
                    overlay_vao.render(moderngl.TRIANGLES)
                if cp_x >= 0:
                    ctx.viewport = (cp_x, oy + EQ_PAD, CP_W, CP_H)
                    color_panel.ensure_size(CP_W, CP_H)
                    cp_tex.write(color_panel.render())
                    cp_tex.use(location=0)
                    overlay_vao.render(moderngl.TRIANGLES)
            ctx.disable(moderngl.BLEND)

            pygame.display.flip()
            clock.tick(FPS)
    finally:
        audio.close()
        pygame.quit()
    return 0


if __name__ == "__main__":
    sys.exit(main())
