"""Resizable pygame + ModernGL cymatics visualizer prototype.

The window is a square render region (600x600 minimum) plus a fixed-width
control rail on the right holding the knobs and mode button. F11 toggles
fullscreen; H toggles the in-view status overlay.
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import moderngl
import numpy as np
import pygame

from audio_engine import AudioEngine, AudioFeatures
from controls import ControlState

VIEW_SIZE = 600          # square render region; also the minimum
RAIL_W = 190             # fixed-width control rail on the right
FPS = 60
SS = 2                   # supersample factor for rail drawing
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


class StatusOverlay:
    """In-view status text (source/bands/fps/peaks). Shown by H state 0."""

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
            f"{source}  sub {features.sub:.2f}  mid {features.mid:.2f}  "
            f"high {features.high:.2f}  {fps:3.0f} fps"
        )
        status_bg = pygame.Rect(int(12 * k), int(10 * k), int(385 * k), int(24 * k))
        pygame.draw.rect(s, (7, 12, 22, 175), status_bg, border_radius=int(7 * k))
        status_text = self.font_small.render(status, True, (170, 205, 214))
        s.blit(status_text, (int(20 * k), int(14 * k)))

        peaks = " / ".join(f"{p:.0f}" for p in features.peaks_hz)
        peak_text = self.font_tiny.render(f"peaks {peaks} Hz", True, (108, 141, 154))
        s.blit(
            peak_text,
            (side - peak_text.get_width() - int(14 * k), side - int(32 * k)),
        )

        return pygame.image.tostring(s, "RGBA", True)


class KnobPanel:
    """Always-visible control rail rendered outside the square viewport.

    Drawn at SS x resolution into a texture; the GPU downsamples it into the
    rail viewport so edges come out clean instead of aliased. The knob's static
    layers (shadow, fluted cap, tick marks) are prerendered once per resize;
    only the pointer notch and text change per frame.
    """

    LABELS = {1: "Grains", 2: "Hz Scale", 3: "Chladni/Harm", 4: "Smooth"}
    DOUBLE_CLICK_MS = 350

    def __init__(self, controls: ControlState) -> None:
        self.controls = controls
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

        # Mode row: an inset white "MODE" push-button plus a same-height square
        # digit display to its right, both recessed into the panel.
        margin = 14 * SS
        btn_h = 40 * SS
        sq = 26 * SS
        gap = 14 * SS
        row_y = 32 * SS
        mode_w = sw - 2 * margin - sq - gap
        self.mode_face = pygame.Rect(margin, row_y, mode_w, btn_h)
        self.digit_face = pygame.Rect(
            margin + mode_w + gap, row_y + (btn_h - sq) // 2, sq, sq
        )
        self.digit_well = self.digit_face.inflate(8 * SS, 8 * SS)
        self.mode_rect = self.mode_face
        self.font_mode = pygame.font.SysFont("arial", 16 * SS, bold=True)
        self.font_mode_btn = pygame.font.SysFont("arial", 15 * SS, bold=True)

        top = 96 * SS
        bottom = sh - 12 * SS
        self.block = (bottom - top) / 4.0
        self.knob_r = int(min(sw * 0.30, self.block * 0.28))
        self.knob_cx = sw // 2
        self.knob_cys = [int(top + self.block * (i + 0.5)) for i in range(4)]
        self.tick_outer = self.knob_r + int(14 * SS)
        self._rail_bg = self._build_rail_bg(sw, sh)
        self._knob_base = self._build_knob_base()

    def _build_rail_bg(self, sw: int, sh: int) -> pygame.Surface:
        """Brushed dark-metal panel: horizontal grain plus a soft vertical sheen."""
        bg = pygame.Surface((sw, sh))
        rng = random.Random(20261203)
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

    def _build_knob_base(self) -> pygame.Surface:
        r = self.knob_r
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

    def knob_at(self, pos: tuple[int, int]) -> int:
        x, y = pos[0] * SS, pos[1] * SS
        for index, cy in enumerate(self.knob_cys, start=1):
            if math.hypot(x - self.knob_cx, y - cy) <= self.tick_outer + 6 * SS:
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
        if self.mode_rect.collidepoint(pos[0] * SS, pos[1] * SS):
            self.controls.cycle_mode()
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

    def _draw_knob(self, index: int) -> None:
        cx, cy, r = self.knob_cx, self.knob_cys[index - 1], self.knob_r
        pad = int(18 * SS)
        self.surface.blit(self._knob_base, (cx - r - pad, cy - r - pad))

        value = self.controls.get_knob(index)
        if self.dragging_knob == index:
            pygame.draw.circle(
                self.surface, (95, 235, 255), (cx, cy), r + 2 * SS, 2 * SS
            )

        # White pointer notch on the cap.
        angle = math.radians(225.0 - 270.0 * value)
        c, sn = math.cos(angle), math.sin(angle)
        notch_start = (cx + c * r * 0.50, cy - sn * r * 0.50)
        notch_end = (cx + c * r * 0.86, cy - sn * r * 0.86)
        pygame.draw.line(
            self.surface, (236, 240, 244), notch_start, notch_end, 3 * SS
        )
        pygame.draw.circle(
            self.surface,
            (236, 240, 244),
            (int(notch_end[0]), int(notch_end[1])),
            int(2.5 * SS),
        )

        # Readout sits inside the cap dish; the label goes underneath the ticks.
        value_text = self.font_value.render(f"{value:.2f}", True, (168, 180, 192))
        self.surface.blit(
            value_text, value_text.get_rect(center=(cx, cy + r * 0.30))
        )
        label_text = self.font_label.render(self.LABELS[index], True, (238, 242, 246))
        self.surface.blit(
            label_text,
            label_text.get_rect(center=(cx, cy + self.tick_outer + 12 * SS)),
        )

    def _draw_inset(self, well: pygame.Rect, face: pygame.Rect) -> None:
        """Recessed dark well with a white face set inside it."""
        s = self.surface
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

    def render(self) -> bytes:
        s = self.surface
        s.blit(self._rail_bg, (0, 0))
        pygame.draw.line(
            s, (70, 82, 96, 200), (1, 0), (1, self.h * SS), 2 * SS
        )

        # Mode row: raised black "MODE" push-button, with the inset white
        # square digit display to its right at the same height.
        face = self.mode_face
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
        mode_text = self.font_mode_btn.render("MODE", True, (240, 244, 248))
        s.blit(mode_text, mode_text.get_rect(center=face.center))

        self._draw_inset(self.digit_well, self.digit_face)
        digit = self.font_mode.render(
            str(self.controls.active_mode), True, (196, 32, 44)
        )
        s.blit(digit, digit.get_rect(center=self.digit_face.center))

        for index in (1, 2, 3, 4):
            self._draw_knob(index)

        return pygame.image.tostring(self.surface, "RGBA", True)


def make_fullscreen_triangle(ctx: moderngl.Context, program: moderngl.Program):
    vertices = np.array(
        [
            -1.0, -1.0,
             3.0, -1.0,
            -1.0,  3.0,
        ],
        dtype=np.float32,
    )
    vbo = ctx.buffer(vertices.tobytes())
    return ctx.vertex_array(program, [(vbo, "2f", "in_pos")])


def set_uniform(program: moderngl.Program, name: str, value) -> None:
    if name in program:
        program[name].value = value


def main() -> int:
    pygame.init()
    pygame.display.set_caption(
        "Square Cymatics Visualizer — H status, T test tone, F11 fullscreen"
    )
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, 3)
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION, 3)
    pygame.display.gl_set_attribute(
        pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE
    )
    pygame.display.gl_set_attribute(pygame.GL_DOUBLEBUFFER, 1)
    flags = pygame.OPENGL | pygame.DOUBLEBUF | pygame.RESIZABLE
    pygame.display.set_mode((VIEW_SIZE + RAIL_W, VIEW_SIZE), flags)

    ctx = moderngl.create_context()
    fragment_source = (ROOT / "shaders" / "cymatics.glsl").read_text(encoding="utf-8")
    cymatics_program = ctx.program(vertex_shader=VERTEX_SHADER, fragment_shader=fragment_source)
    overlay_program = ctx.program(
        vertex_shader=VERTEX_SHADER, fragment_shader=OVERLAY_FRAGMENT_SHADER
    )
    cymatics_vao = make_fullscreen_triangle(ctx, cymatics_program)
    overlay_vao = make_fullscreen_triangle(ctx, overlay_program)

    overlay_tex = ctx.texture((VIEW_SIZE, VIEW_SIZE), 4)
    overlay_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
    overlay_tex_size = VIEW_SIZE
    rail_tex = ctx.texture((RAIL_W * SS, VIEW_SIZE * SS), 4)
    rail_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
    rail_tex_size = (RAIL_W * SS, VIEW_SIZE * SS)
    set_uniform(overlay_program, "u_tex", 0)

    controls = ControlState(active_mode=1)
    hud = StatusOverlay()
    knobs = KnobPanel(controls)
    audio = AudioEngine()
    audio.start()

    clock = pygame.time.Clock()
    running = True
    fullscreen = False
    # H cycles: 0 = status + rail, 1 = rail only, 2 = visualizer only
    ui_state = 0
    win_w, win_h = VIEW_SIZE + RAIL_W, VIEW_SIZE

    def in_rail(pos: tuple[int, int], rail_x: int, rail_y: int, rail_h: int) -> bool:
        return rail_x <= pos[0] < rail_x + RAIL_W and rail_y <= pos[1] < rail_y + rail_h

    try:
        while running:
            # Layout: the square view plus its rail form one centered unit.
            rail_on = ui_state < 2
            rail_w = RAIL_W if rail_on else 0
            side = min(win_w - rail_w, win_h)
            ox = (win_w - (side + rail_w)) // 2
            oy = (win_h - side) // 2
            rail_x = ox + side

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.VIDEORESIZE and not fullscreen:
                    win_w = max(VIEW_SIZE + RAIL_W, event.w)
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
                            win_w, win_h = VIEW_SIZE + RAIL_W, VIEW_SIZE
                            pygame.display.set_mode((win_w, win_h), flags)
                    elif event.key == pygame.K_h:
                        ui_state = (ui_state + 1) % 3
                    elif event.key == pygame.K_t:
                        audio.toggle_test_tone()
                    elif pygame.K_0 <= event.key <= pygame.K_4:
                        controls.set_mode(event.key - pygame.K_0)
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    if rail_on and in_rail(event.pos, rail_x, oy, side):
                        knobs.mouse_down(
                            (event.pos[0] - rail_x, event.pos[1] - oy)
                        )
                elif event.type == pygame.MOUSEWHEEL and rail_on:
                    pos = pygame.mouse.get_pos()
                    if in_rail(pos, rail_x, oy, side):
                        knobs.wheel((pos[0] - rail_x, pos[1] - oy), event.y)
                elif event.type == pygame.MOUSEMOTION:
                    if rail_on:
                        knobs.mouse_move((event.pos[0] - rail_x, event.pos[1] - oy))
                elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                    knobs.mouse_up()

            audio.smoothing = controls.knob_4
            features = audio.update()
            elapsed = pygame.time.get_ticks() / 1000.0

            ctx.clear(0.005, 0.008, 0.018, 1.0)

            ctx.viewport = (ox, oy, side, side)
            set_uniform(cymatics_program, "u_resolution", (float(side), float(side)))
            set_uniform(cymatics_program, "u_origin", (float(ox), float(oy)))
            set_uniform(cymatics_program, "u_time", elapsed)
            set_uniform(cymatics_program, "u_bands", (features.sub, features.mid, features.high))
            set_uniform(cymatics_program, "u_peaks", tuple(float(p) for p in features.peaks_hz))
            set_uniform(cymatics_program, "u_grain", controls.knob_1)
            set_uniform(cymatics_program, "u_hz_scale", controls.knob_2)
            set_uniform(cymatics_program, "u_blend", controls.knob_3)
            set_uniform(cymatics_program, "u_mode", controls.active_mode)
            cymatics_vao.render(moderngl.TRIANGLES)

            ctx.enable(moderngl.BLEND)
            if ui_state == 0:
                if side != overlay_tex_size:
                    overlay_tex = ctx.texture((side, side), 4)
                    overlay_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
                    overlay_tex_size = side
                hud.ensure_size(side)
                overlay_tex.write(hud.render(features, clock.get_fps()))
                overlay_tex.use(location=0)
                overlay_vao.render(moderngl.TRIANGLES)

            if rail_on:
                ctx.viewport = (rail_x, oy, RAIL_W, side)
                wanted_rail = (RAIL_W * SS, side * SS)
                if wanted_rail != rail_tex_size:
                    rail_tex = ctx.texture(wanted_rail, 4)
                    rail_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
                    rail_tex_size = wanted_rail
                knobs.ensure_size(RAIL_W, side)
                rail_tex.write(knobs.render())
                rail_tex.use(location=0)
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
