"""Resizable pygame + ModernGL cymatics visualizer prototype.

The window is a square render region (600x600 minimum) centered in the
window, flanked on the left by a stacked EQ spectrum strip + color panel
and on the right by a fixed-width control rail. F11 toggles fullscreen;
H cycles status/panel visibility (all -> panels only -> visualizer only).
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

from audio_engine import AudioEngine, AudioFeatures, SPECTRUM_BINS
from controls import ControlState

VIEW_SIZE = 600          # square render region; also the minimum
RAIL_W = 240             # fixed-width control rail on the right (2 columns)
EQ_W = 384               # EQ meter strip pinned to the square's left edge
EQ_PAD = 10              # padding inside the EQ strip
CP_W = EQ_W              # color panel shares the EQ strip's width
CP_H = 300               # color panel height beneath the EQ strip
FPS = 60
SS = 2                   # supersample factor for rail drawing
STATE_W, STATE_H = 512, 256   # particle state texture -> 131072 grains
DEN_SIZE = 256           # grain-density splat texture
PARTICLE_COUNT = STATE_W * STATE_H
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
# GPU particle physics: ping-pong float textures hold (x, y, vx, vy) per grain.
# ---------------------------------------------------------------------------

SIM_FRAGMENT_SHADER = """
#version 330 core
uniform sampler2D u_state;      // (x, y, vx, vy), pos in [0,1] plate space
uniform sampler2D u_density;    // screen-space grain density splat
uniform vec3 u_bands;
uniform vec3 u_peaks;
uniform float u_time;
uniform float u_drive_hz;   // knob 2: plate drive frequency in Hz (40-4000)
uniform float u_chladni;    // knob 3: Chladni field gain
uniform float u_harm;       // knob 6: harmonic field gain
uniform float u_grain;
uniform float u_dt;

in vec2 v_uv;
out vec4 f_out;

const float PI = 3.141592653589793;

float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

float chladni(vec2 q, float n, float m) {
    return cos(PI * n * q.x) * cos(PI * m * q.y)
         + cos(PI * m * q.x) * cos(PI * n * q.y);
}

float harmonic_field(vec2 q, float hz) {
    float field = 0.0;
    float norm = 0.0;
    for (int harmonic = 1; harmonic <= 5; harmonic++) {
        float h = float(harmonic);
        float drive = max(hz, 40.0) * h * 0.002;
        float cross_terms = sin(PI * drive * q.x + u_time * (0.35 + 0.08 * h))
                          * sin(PI * (drive + 0.31 * h) * q.y - u_time * 0.23);
        field += cross_terms / h;
        norm += 1.0 / h;
    }
    return field / max(norm, 0.0001);
}

float field_at(vec2 q, float n, float m, float hz,
               float cgain, float hgain) {
    // Independent gains: both at zero means a flat, dead plate.
    return chladni(q, n, m) * cgain + harmonic_field(q, hz) * hgain;
}

void main() {
    vec4 s = texelFetch(u_state, ivec2(gl_FragCoord.xy), 0);
    vec2 pos = s.xy;
    vec2 vel = s.zw;
    vec2 p = pos * 2.0 - 1.0;
    float dt60 = u_dt * 60.0;

    float bass = clamp(u_bands.x, 0.0, 1.0);
    float mid = clamp(u_bands.y, 0.0, 1.0);
    float high = clamp(u_bands.z, 0.0, 1.0);
    float energy = clamp(0.48 * bass + 0.34 * mid + 0.24 * high, 0.0, 1.0);

    // The drive dial sets the base excitation in Hz (40-4000); the audio's
    // dominant pitch detunes it a few percent, so the figure morphs with the
    // music around the dialed frequency like a drifting plate driver. The
    // detune scales with mode order (wob) so dense high-frequency figures
    // keep moving instead of looking frozen — must match cymatics.glsl.
    float hz = u_drive_hz;
    float t_peak = clamp(log(max(u_peaks.x, 40.0) / 40.0) / log(100.0), 0.0, 1.0);
    float t_dial = clamp(log(hz / 40.0) / log(100.0), 0.0, 1.0);
    float wob = 0.6 + 0.9 * t_dial;
    float t = t_dial + 0.3 * wob * (t_peak - 0.5);
    hz = 40.0 * pow(100.0, t);
    float n = 1.0 + t * 6.0;
    float m = 2.5 + t * 7.0;

    float Z = field_at(p, n, m, hz, u_chladni, u_harm);
    float absZ = abs(Z);

    // Gradient of |Z| for node-seeking and the Newton step below.
    float e = 0.008;
    float gx = (abs(field_at(p + vec2(e, 0.0), n, m, hz, u_chladni, u_harm))
              - abs(field_at(p - vec2(e, 0.0), n, m, hz, u_chladni, u_harm))) / (2.0 * e);
    float gy = (abs(field_at(p + vec2(0.0, e), n, m, hz, u_chladni, u_harm))
              - abs(field_at(p - vec2(0.0, e), n, m, hz, u_chladni, u_harm))) / (2.0 * e);
    vec2 grad_z = vec2(gx, gy);
    float gm = length(grad_z);

    // Nodal attraction as acceleration: grains gain velocity toward the
    // nearest Z = 0 contour and coast there on momentum. No position
    // teleport — pos += vel * u_dt is the only place positions advance, so
    // streams of sand visibly glide when the pattern shifts.
    if (gm > 1e-4) {
        float dist = absZ / gm;
        vec2 pull_dir = -grad_z / gm;
        vel += pull_dir * clamp(dist * 1.4, 0.0, 0.35) * dt60;
    }
    // Unit tangent along the local nodal line, used below to spread grains
    // evenly along ridges instead of letting them slide into clumps.
    vec2 tangent = vec2(-grad_z.y, grad_z.x) / max(gm, 1e-4);

    // Gentle edge repulsion keeps sand inside the square borders without a
    // hard clamp, so grains cover the full plate including corners.
    vec2 edge_rep = vec2(
        (1.0 - smoothstep(0.0, 0.02, pos.x)) - smoothstep(0.98, 1.0, pos.x),
        (1.0 - smoothstep(0.0, 0.02, pos.y)) - smoothstep(0.98, 1.0, pos.y));
    vel += edge_rep * 2.0 * dt60;

    // Acoustic bounce: a smooth spatial wave drives the kicks instead of
    // white noise, so neighboring grains move together in cohesive streams
    // rather than twinkling independently. Still gated by |Z|^1.5.
    vec2 seed = gl_FragCoord.xy;
    vec2 wave_kick = vec2(
        sin(pos.y * 28.0 + u_time * 3.5 + seed.x * 0.01),
        cos(pos.x * 28.0 - u_time * 3.1 + seed.y * 0.01));
    vel += wave_kick * pow(absZ, 1.5) * (0.12 + 0.9 * energy)
         * (0.25 + u_grain) * dt60;

    // Transient scatter: a sharp energy spike briefly disperses settled
    // sand so grains redistribute fresh across the plate on each new hit.
    vec2 scatter = vec2(hash12(seed * 4.13 + u_time * 3.7),
                        hash12(seed * 2.27 - u_time * 2.9)) - 0.5;
    vel += scatter * smoothstep(0.65, 0.85, energy) * 2.0 * dt60;

    // Grain-to-grain bumping: repulsion along -grad(density) with a wide
    // 9-tap stencil and soft tanh saturation, so dense ridges spread gently
    // instead of ping-ponging grains frame to frame.
    vec2 duv = 1.0 / vec2(textureSize(u_density, 0));
    vec2 st = 2.0 * duv;
    vec2 pc = clamp(pos, 0.0, 1.0);
    float dR = texture(u_density, clamp(pc + vec2(st.x, 0.0), 0.0, 1.0)).x
             + texture(u_density, clamp(pc + vec2(st.x, st.y), 0.0, 1.0)).x
             + texture(u_density, clamp(pc + vec2(st.x, -st.y), 0.0, 1.0)).x;
    float dL = texture(u_density, clamp(pc - vec2(st.x, 0.0), 0.0, 1.0)).x
             + texture(u_density, clamp(pc - vec2(st.x, -st.y), 0.0, 1.0)).x
             + texture(u_density, clamp(pc - vec2(st.x, st.y), 0.0, 1.0)).x;
    float dU = texture(u_density, clamp(pc + vec2(-st.x, st.y), 0.0, 1.0)).x
             + texture(u_density, clamp(pc + vec2(0.0, st.y), 0.0, 1.0)).x
             + texture(u_density, clamp(pc + vec2(st.x, st.y), 0.0, 1.0)).x;
    float dD = texture(u_density, clamp(pc + vec2(-st.x, -st.y), 0.0, 1.0)).x
             + texture(u_density, clamp(pc + vec2(0.0, -st.y), 0.0, 1.0)).x
             + texture(u_density, clamp(pc + vec2(st.x, -st.y), 0.0, 1.0)).x;
    vec2 grad_d = tanh(vec2(dR - dL, dU - dD) * 0.6);
    // Crowded grains push each other sideways ALONG the nodal curves so
    // ridges fill evenly end to end; normal repulsion stays weak so grains
    // pack onto the Z = 0 spine instead of forming hollow double-rails.
    float along = dot(-grad_d, tangent);
    vel += tangent * along * (0.35 + 0.8 * u_grain) * dt60;
    vel -= grad_d * 0.05 * dt60;

    // Curve-hugging: near a nodal line, bleed off velocity that points away
    // from it so fast-morphing bends don't throw grains off the curve.
    float near = 1.0 - smoothstep(0.0, 0.08, absZ);
    vec2 normal_dir = grad_z / max(gm, 1e-4);
    vel -= normal_dir * dot(vel, normal_dir) * near * 0.5 * dt60;

    // Anisotropic groove damping: velocity splits into the component
    // perpendicular to the nodal line (v_perp, along grad_z) and the
    // component along it (v_tang). Near a line v_perp is crushed so grains
    // glide into the groove and stop instead of oscillating across it,
    // while v_tang stays loose so sand keeps flowing along the curves.
    float settle = 1.0 - smoothstep(0.0, 0.06, absZ);
    vec2 n_dir = grad_z / max(gm, 1e-4);
    float v_perp = dot(vel, n_dir);
    vec2 v_tang = vel - n_dir * v_perp;
    v_perp *= pow(mix(0.84, 0.30, settle), dt60);
    v_tang *= pow(mix(0.84, 0.75, settle), dt60);
    vel = n_dir * v_perp + v_tang;
    // A grain parked on a line and barely moving freezes solid.
    if (absZ < 0.04 && length(vel) < 0.02) {
        vel *= pow(0.08, dt60);
    }
    pos += vel * u_dt;

    // NaN guard: a corrupted grain respawns at a random plate position.
    if (isnan(pos.x) || isnan(pos.y)) {
        pos = vec2(hash12(seed * 3.1 + u_time), hash12(seed * 5.7 - u_time));
        vel = vec2(0.0);
    }

    // Elastic-ish boundary bounce at the square plate edges.
    float restitution = 0.45;
    if (pos.x < 0.0) { pos.x = -pos.x;            vel.x =  abs(vel.x) * restitution; }
    if (pos.x > 1.0) { pos.x = 2.0 - pos.x;       vel.x = -abs(vel.x) * restitution; }
    if (pos.y < 0.0) { pos.y = -pos.y;            vel.y =  abs(vel.y) * restitution; }
    if (pos.y > 1.0) { pos.y = 2.0 - pos.y;       vel.y = -abs(vel.y) * restitution; }

    f_out = vec4(clamp(pos, 0.0, 1.0), vel);
}
"""

PARTICLE_VERTEX_SHADER = """
#version 330 core
uniform sampler2D u_state;
uniform sampler2D u_plate;  // rendered plate color, for translucent tint
uniform ivec2 u_state_size;
uniform float u_point_size;
out float v_speed;
out vec3 v_col;
void main() {
    int id = gl_VertexID;
    vec4 s = texelFetch(u_state, ivec2(id % u_state_size.x, id / u_state_size.x), 0);
    gl_Position = vec4(s.xy * 2.0 - 1.0, 0.0, 1.0);
    gl_PointSize = u_point_size;
    v_speed = clamp(length(s.zw) * 30.0, 0.0, 1.0);
    // Translucent grains: take on the plate color beneath their position.
    v_col = texture(u_plate, s.xy).rgb;
}
"""

PARTICLE_FRAGMENT_SHADER = """
#version 330 core
uniform vec3 u_col;   // faint palette ambient for grains off the lines
in float v_speed;
in vec3 v_col;
out vec4 f_color;
void main() {
    float d = length(gl_PointCoord - vec2(0.5));
    float a = exp(-d * d * 8.0);
    // Translucent: mostly the plate color sampled under the grain, plus a
    // whisper of palette ambient so dust off the lines still reads.
    vec3 col = v_col * (0.9 + 0.6 * v_speed) + u_col * 0.07;
    f_color = vec4(col, a * 0.22);
}
"""

DENSITY_FRAGMENT_SHADER = """
#version 330 core
out vec4 f_color;
void main() {
    float d = length(gl_PointCoord - vec2(0.5));
    f_color = vec4(smoothstep(0.5, 0.0, d) * 0.25, 0.0, 0.0, 1.0);
}
"""

# Decay pass for the particle trail FBO: drawn with blending
# (ZERO, ONE_MINUS_SRC_ALPHA) so the previous frame's layer fades by
# u_decay each frame — exponential phosphor persistence.
TRAIL_FRAGMENT_SHADER = """
#version 330 core
uniform float u_decay;
out vec4 f_color;
void main() {
    f_color = vec4(0.0, 0.0, 0.0, u_decay);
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
    """Raised black push-button in the same style as the rail's MODE key."""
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
            f"high {features.high:.2f}  agc x{features.auto_gain:.1f}  "
            f"{fps:3.0f} fps"
        )
        status_bg = pygame.Rect(int(12 * k), int(10 * k), int(455 * k), int(24 * k))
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

    LABELS = {
        1: "Grains", 2: "Freq", 3: "Chladni", 4: "Smooth",
        5: "Dim", 6: "Harmonic", 7: "Amp", 8: "Sharp",
    }
    # (column, row): the left column holds the original five knobs; the
    # right column groups the field-shaping trio — Amp, Harmonic, Sharp —
    # centered on the Chladni/Harmonic pair row.
    LAYOUT = {
        1: (0, 0), 2: (0, 1), 3: (0, 2), 4: (0, 3), 5: (0, 4),
        7: (1, 1), 6: (1, 2), 8: (1, 3),
    }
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
        self.block = (bottom - top) / 5.0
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
        cx, cy = self.knob_pos[index]
        value = self.controls.get_knob(index)
        # The frequency dial reads out in Hz like a plate driver.
        if index == 2:
            readout = f"{40.0 * (100.0 ** value):.0f} Hz"
        else:
            readout = f"{value:.2f}"
        draw_knob(
            self.surface, self._knob_base, self.knob_r, self.tick_outer,
            cx, cy, value, self.dragging_knob == index,
            self.font_label, self.font_value, self.LABELS[index], readout,
        )

    def render(self) -> bytes:
        s = self.surface
        s.blit(self._rail_bg, (0, 0))
        pygame.draw.line(
            s, (70, 82, 96, 200), (1, 0), (1, self.h * SS), 2 * SS
        )

        # Mode row: raised black "MODE" push-button, with the inset white
        # square digit display to its right at the same height. Modes are
        # presented as 1-3 on the seven-segment-style display.
        draw_push_button(s, self.mode_face, "MODE", self.font_mode_btn)

        draw_inset(s, self.digit_well, self.digit_face)
        digit = self.font_mode.render(
            str(self.controls.active_mode + 1), True, (196, 32, 44)
        )
        s.blit(digit, digit.get_rect(center=self.digit_face.center))

        for index in (1, 2, 3, 4, 5, 6, 7, 8):
            self._draw_knob(index)

        return pygame.image.tostring(self.surface, "RGBA", True)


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

    def render(self, spectrum: tuple[float, ...], dt: float) -> bytes:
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

        return pygame.image.tostring(s, "RGBA", True)


class ColorPanel:
    """Synth-style color/gradient section pinned beneath the EQ strip.

    Two HSV color wheels pick Color A and Color B directly — angle sets
    hue, distance from center sets saturation, with a live indicator dot
    and swatch chip under each wheel. Two push-buttons cycle the blend
    mode (SOLID -> GRADIENT -> AUDIO) and the MONO key (LED lit = overlays
    share the base palette; dark = overlay modes render flat in Color B).
    Shares the rail's brushed-metal chrome.
    """

    MODE_NAMES = ("SOLID", "GRADIENT", "AUDIO")
    DEFAULTS = {"a": (0.07, 0.95), "b": (0.55, 0.80)}
    KNOBS = {"a": (9, 10), "b": (11, 12)}   # (hue knob, sat knob)
    DOUBLE_CLICK_MS = 350
    HEIGHT = 300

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
        gap = 10 * SS
        btn_h = 34 * SS
        btn_y = 30 * SS
        self.mode_face = pygame.Rect(margin, btn_y, int(sw * 0.55), btn_h)
        self.link_face = pygame.Rect(
            self.mode_face.right + gap, btn_y,
            sw - margin - self.mode_face.right - gap, btn_h,
        )

        # Two color wheels side by side; a swatch chip + label sit under
        # each wheel.
        self.wheel_r = 66 * SS
        wheel_cy = 172 * SS
        self.wheel_center = {
            "a": (int(sw * 0.25), wheel_cy),
            "b": (int(sw * 0.75), wheel_cy),
        }
        chip_side = 16 * SS
        chip_y = wheel_cy + self.wheel_r + 16 * SS
        self.chip = {
            which: pygame.Rect(cx - 36 * SS, chip_y, chip_side, chip_side)
            for which, (cx, _) in self.wheel_center.items()
        }
        self._wheel = build_color_wheel(2 * self.wheel_r)
        self._rail_bg = build_rail_bg(sw, sh, seed=77)

    def _color_rgb(self, which: str) -> tuple[int, int, int]:
        hue_knob, sat_knob = self.KNOBS[which]
        r, g, b = colorsys.hsv_to_rgb(
            self.controls.get_knob(hue_knob),
            self.controls.get_knob(sat_knob),
            0.92,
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
        hue = math.atan2(-dy, dx) / math.tau % 1.0
        sat = min(1.0, math.hypot(dx, dy) / self.wheel_r)
        hue_knob, sat_knob = self.KNOBS[which]
        self.controls.set_knob(hue_knob, hue)
        self.controls.set_knob(sat_knob, sat)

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
        x, y = pos[0] * SS, pos[1] * SS
        if self.mode_face.collidepoint(x, y):
            self.controls.cycle_color_mode()
            return True
        if self.link_face.collidepoint(x, y):
            self.controls.toggle_color_link()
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
        # Accent edge toward the square on the right side of the panel.
        pygame.draw.line(
            s, (70, 82, 96, 200),
            (self.w * SS - 2, 0), (self.w * SS - 2, self.h * SS), 2 * SS
        )
        title = self.font_title.render("COLOR", True, (150, 160, 172))
        s.blit(title, (14 * SS, 8 * SS))

        mode_label = "MODE  " + self.MODE_NAMES[self.controls.color_mode]
        draw_push_button(s, self.mode_face, mode_label, self.font_btn)
        # MONO key with a status LED: lit = one palette across all modes,
        # dark = overlay modes split to a complementary palette.
        draw_push_button(s, self.link_face, "MONO", self.font_btn,
                         text_dx=-8 * SS)
        mono_on = self.controls.color_link == 0
        led_c = (self.link_face.right - 16 * SS, self.link_face.centery)
        pygame.draw.circle(s, (10, 12, 14), led_c, 6 * SS)
        pygame.draw.circle(
            s, (118, 235, 128) if mono_on else (58, 64, 70), led_c, 4 * SS
        )
        if mono_on:
            pygame.draw.circle(s, (205, 255, 210), led_c, int(1.5 * SS))

        for which in ("a", "b"):
            cx, cy = self.wheel_center[which]
            s.blit(self._wheel, (cx - self.wheel_r, cy - self.wheel_r))

            # Indicator dot at the current (hue, sat) position.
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

            # Swatch chip + label beneath the wheel.
            chip = self.chip[which]
            pygame.draw.rect(
                s, (8, 9, 11), chip.inflate(4 * SS, 4 * SS),
                border_radius=2 * SS,
            )
            pygame.draw.rect(s, rgb, chip, border_radius=2 * SS)
            label = self.font_label.render(
                "COLOR " + which.upper(), True, (238, 242, 246)
            )
            s.blit(label, (chip.right + 8 * SS, chip.y - 1 * SS))

        return pygame.image.tostring(s, "RGBA", True)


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
    pygame.display.set_mode((VIEW_SIZE + EQ_W + RAIL_W, VIEW_SIZE), flags)

    ctx = moderngl.create_context()
    fragment_source = (ROOT / "shaders" / "cymatics.glsl").read_text(encoding="utf-8")
    cymatics_program = ctx.program(vertex_shader=VERTEX_SHADER, fragment_shader=fragment_source)
    overlay_program = ctx.program(
        vertex_shader=VERTEX_SHADER, fragment_shader=OVERLAY_FRAGMENT_SHADER
    )
    cymatics_vao = make_fullscreen_triangle(ctx, cymatics_program)
    overlay_vao = make_fullscreen_triangle(ctx, overlay_program)

    # Particle system: ping-pong state FBOs, a density splat FBO, and
    # attribute-less draw VAOs addressed by gl_VertexID.
    sim_program = ctx.program(
        vertex_shader=VERTEX_SHADER, fragment_shader=SIM_FRAGMENT_SHADER
    )
    particle_draw = ctx.program(
        vertex_shader=PARTICLE_VERTEX_SHADER,
        fragment_shader=PARTICLE_FRAGMENT_SHADER,
    )
    density_draw = ctx.program(
        vertex_shader=PARTICLE_VERTEX_SHADER,
        fragment_shader=DENSITY_FRAGMENT_SHADER,
    )
    trail_program = ctx.program(
        vertex_shader=VERTEX_SHADER, fragment_shader=TRAIL_FRAGMENT_SHADER
    )
    trail_vao = make_fullscreen_triangle(ctx, trail_program)
    set_uniform(trail_program, "u_decay", 0.18)
    sim_vao = make_fullscreen_triangle(ctx, sim_program)
    particle_vao = ctx.vertex_array(particle_draw, [])
    density_vao = ctx.vertex_array(density_draw, [])

    state_tex = [
        ctx.texture((STATE_W, STATE_H), 4, dtype="f4") for _ in range(2)
    ]
    state_fbo = [ctx.framebuffer(color_attachments=[t]) for t in state_tex]
    rng = np.random.default_rng(7)
    init = np.zeros((STATE_H, STATE_W, 4), dtype=np.float32)
    init[..., 0] = rng.random((STATE_H, STATE_W), dtype=np.float32)
    init[..., 1] = rng.random((STATE_H, STATE_W), dtype=np.float32)
    state_tex[0].write(init.tobytes())
    state_tex[1].write(init.tobytes())
    density_tex = ctx.texture((DEN_SIZE, DEN_SIZE), 4, dtype="f4")
    density_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
    density_fbo = ctx.framebuffer(color_attachments=[density_tex])
    ctx.enable(moderngl.PROGRAM_POINT_SIZE)

    set_uniform(sim_program, "u_state", 0)
    set_uniform(sim_program, "u_density", 1)
    set_uniform(particle_draw, "u_state", 0)
    set_uniform(particle_draw, "u_state_size", (STATE_W, STATE_H))
    set_uniform(density_draw, "u_state", 0)
    set_uniform(density_draw, "u_state_size", (STATE_W, STATE_H))
    set_uniform(particle_draw, "u_plate", 1)

    overlay_tex = ctx.texture((VIEW_SIZE, VIEW_SIZE), 4)
    overlay_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
    overlay_tex_size = VIEW_SIZE
    trail_tex = ctx.texture((VIEW_SIZE, VIEW_SIZE), 4)
    trail_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
    trail_fbo = ctx.framebuffer(color_attachments=[trail_tex])
    trail_tex_size = VIEW_SIZE
    # The plate renders into its own texture so grains can sample the
    # actual color beneath them — true translucency for every mode.
    plate_tex = ctx.texture((VIEW_SIZE, VIEW_SIZE), 4)
    plate_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
    plate_fbo = ctx.framebuffer(color_attachments=[plate_tex])
    plate_tex_size = VIEW_SIZE
    rail_tex = ctx.texture((RAIL_W * SS, VIEW_SIZE * SS), 4)
    rail_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
    rail_tex_size = (RAIL_W * SS, VIEW_SIZE * SS)
    eq_tex = ctx.texture((EQ_W * SS, VIEW_SIZE * SS), 4)
    eq_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
    eq_tex_size = (EQ_W * SS, VIEW_SIZE * SS)
    cp_tex = ctx.texture((CP_W * SS, CP_H * SS), 4)
    cp_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
    cp_tex_size = (CP_W * SS, CP_H * SS)
    set_uniform(overlay_program, "u_tex", 0)

    controls = ControlState()
    hud = StatusOverlay()
    knobs = KnobPanel(controls)
    eq_panel = EQPanel()
    color_panel = ColorPanel(controls)
    audio = AudioEngine()
    audio.start()
    ping = 0

    clock = pygame.time.Clock()
    running = True
    fullscreen = False
    # H cycles: 0 = status + rail, 1 = rail only, 2 = visualizer only
    ui_state = 0
    win_w, win_h = VIEW_SIZE + EQ_W + RAIL_W, VIEW_SIZE

    def in_rail(pos: tuple[int, int], rail_x: int, rail_y: int, rail_h: int) -> bool:
        return rail_x <= pos[0] < rail_x + RAIL_W and rail_y <= pos[1] < rail_y + rail_h

    def in_color_panel(pos: tuple[int, int], cp_x: int, cp_top: int) -> bool:
        return cp_x <= pos[0] < cp_x + CP_W and cp_top <= pos[1] < cp_top + CP_H

    try:
        while running:
            # Layout: the square view is always centered in the window; the
            # EQ strip pins to its left edge and the rail to its right edge.
            # The square only shifts off-center when the window is too narrow.
            rail_on = ui_state < 2
            rail_w = RAIL_W if rail_on else 0
            eq_w = EQ_W if rail_on else 0
            side = min(win_w - rail_w - eq_w, win_h)
            ox = min(
                max(eq_w, (win_w - side) // 2),
                max(eq_w, win_w - side - rail_w),
            )
            oy = (win_h - side) // 2
            rail_x = ox + side
            eq_x = ox - EQ_W
            # The color panel takes the square's bottom-left corner slot;
            # the EQ strip stacks directly above it.
            cp_x = eq_x
            cp_top = win_h - (oy + EQ_PAD + CP_H)   # window-space top edge

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.VIDEORESIZE and not fullscreen:
                    win_w = max(VIEW_SIZE + EQ_W + RAIL_W, event.w)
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
                            win_w, win_h = VIEW_SIZE + EQ_W + RAIL_W, VIEW_SIZE
                            pygame.display.set_mode((win_w, win_h), flags)
                    elif event.key == pygame.K_h:
                        ui_state = (ui_state + 1) % 3
                    elif event.key == pygame.K_t:
                        audio.toggle_test_tone()
                    elif pygame.K_1 <= event.key <= pygame.K_3:
                        controls.set_mode(event.key - pygame.K_1)
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    if rail_on and in_rail(event.pos, rail_x, oy, side):
                        knobs.mouse_down(
                            (event.pos[0] - rail_x, event.pos[1] - oy)
                        )
                    elif rail_on and in_color_panel(event.pos, cp_x, cp_top):
                        color_panel.mouse_down(
                            (event.pos[0] - cp_x, event.pos[1] - cp_top)
                        )
                elif event.type == pygame.MOUSEWHEEL and rail_on:
                    pos = pygame.mouse.get_pos()
                    if in_rail(pos, rail_x, oy, side):
                        knobs.wheel((pos[0] - rail_x, pos[1] - oy), event.y)
                    elif in_color_panel(pos, cp_x, cp_top):
                        color_panel.wheel((pos[0] - cp_x, pos[1] - cp_top), event.y)
                elif event.type == pygame.MOUSEMOTION:
                    if rail_on:
                        knobs.mouse_move((event.pos[0] - rail_x, event.pos[1] - oy))
                        color_panel.mouse_move(
                            (event.pos[0] - cp_x, event.pos[1] - cp_top)
                        )
                elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                    knobs.mouse_up()
                    color_panel.mouse_up()

            audio.smoothing = controls.knob_4
            features = audio.update()
            elapsed = pygame.time.get_ticks() / 1000.0
            dt = min(clock.get_time() / 1000.0, 0.05)
            # The Grains knob is a live particle count: 0 kills all grains,
            # 1.0 keeps the full 32768-grain population.
            grain_count = int(PARTICLE_COUNT * controls.knob_1)
            # Knob 2 is a log-scale frequency dial: 40 Hz -> 4 kHz, like the
            # oscillator on a real Chladni driver.
            drive_hz = 40.0 * (100.0 ** controls.knob_2)

            # Particle physics 1/2: splat grains into the density texture.
            density_fbo.use()
            ctx.viewport = (0, 0, DEN_SIZE, DEN_SIZE)
            ctx.clear(0.0, 0.0, 0.0, 0.0)
            state_tex[ping].use(location=0)
            set_uniform(density_draw, "u_point_size", 6.0)
            ctx.enable(moderngl.BLEND)
            ctx.blend_func = (moderngl.ONE, moderngl.ONE)
            if grain_count:
                density_vao.render(moderngl.POINTS, vertices=grain_count)
            ctx.disable(moderngl.BLEND)
            ctx.blend_func = moderngl.DEFAULT_BLENDING

            # Particle physics 2/2: simulate into the other state texture.
            state_fbo[ping ^ 1].use()
            ctx.viewport = (0, 0, STATE_W, STATE_H)
            state_tex[ping].use(location=0)
            density_tex.use(location=1)
            set_uniform(sim_program, "u_dt", dt)
            set_uniform(sim_program, "u_time", elapsed)
            set_uniform(sim_program, "u_bands", (features.sub, features.mid, features.high))
            set_uniform(sim_program, "u_peaks", tuple(float(p) for p in features.peaks_hz))
            set_uniform(sim_program, "u_drive_hz", drive_hz)
            set_uniform(sim_program, "u_chladni", controls.knob_3)
            set_uniform(sim_program, "u_harm", controls.knob_6)
            set_uniform(sim_program, "u_grain", controls.knob_1)
            sim_vao.render(moderngl.TRIANGLES)
            ping ^= 1

            # The plate renders into its own FBO in local coordinates, then
            # blits to the screen — grains sample this texture for their
            # translucent tint in the trail pass below.
            if plate_tex_size != side:
                plate_tex = ctx.texture((side, side), 4)
                plate_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
                plate_fbo = ctx.framebuffer(color_attachments=[plate_tex])
                plate_tex_size = side
            plate_fbo.use()
            ctx.viewport = (0, 0, side, side)
            set_uniform(cymatics_program, "u_resolution", (float(side), float(side)))
            set_uniform(cymatics_program, "u_origin", (0.0, 0.0))
            set_uniform(cymatics_program, "u_time", elapsed)
            set_uniform(cymatics_program, "u_bands", (features.sub, features.mid, features.high))
            set_uniform(cymatics_program, "u_peaks", tuple(float(p) for p in features.peaks_hz))
            set_uniform(cymatics_program, "u_grain", controls.knob_1)
            set_uniform(cymatics_program, "u_drive_hz", drive_hz)
            set_uniform(cymatics_program, "u_chladni", controls.knob_3)
            set_uniform(cymatics_program, "u_harm", controls.knob_6)
            set_uniform(cymatics_program, "u_amp", controls.knob_7)
            set_uniform(cymatics_program, "u_sharp", controls.knob_8)
            set_uniform(cymatics_program, "u_dim", controls.knob_5)
            set_uniform(cymatics_program, "u_mode", controls.active_mode)
            # Left-panel palette: knob 9/11 = hue, 10/12 = saturation.
            col_a = colorsys.hsv_to_rgb(controls.knob_9, controls.knob_10, 0.92)
            col_b = colorsys.hsv_to_rgb(controls.knob_11, controls.knob_12, 0.92)
            set_uniform(cymatics_program, "u_col_a", col_a)
            set_uniform(cymatics_program, "u_col_b", col_b)
            # Grains tint with Color A so they read as translucent plate dust.
            set_uniform(particle_draw, "u_col", col_a)
            set_uniform(cymatics_program, "u_col_mode", controls.color_mode)
            set_uniform(cymatics_program, "u_col_link", controls.color_link)
            set_uniform(
                cymatics_program, "u_particles",
                min(1.0, controls.knob_1 * 4.0),
            )
            cymatics_vao.render(moderngl.TRIANGLES)

            ctx.screen.use()
            ctx.clear(0.005, 0.008, 0.018, 1.0)
            ctx.viewport = (ox, oy, side, side)
            plate_tex.use(location=0)
            overlay_vao.render(moderngl.TRIANGLES)

            # Phosphor trail: the particle layer lives in a persistent FBO
            # that fades ~18% per frame, so migrating grains leave silky
            # continuous trails instead of twinkling dots.
            if trail_tex_size != side:
                trail_tex = ctx.texture((side, side), 4)
                trail_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
                trail_fbo = ctx.framebuffer(color_attachments=[trail_tex])
                trail_tex_size = side
            trail_fbo.use()
            ctx.viewport = (0, 0, side, side)
            ctx.enable(moderngl.BLEND)
            ctx.blend_func = (moderngl.ZERO, moderngl.ONE_MINUS_SRC_ALPHA)
            trail_vao.render(moderngl.TRIANGLES)
            if grain_count:
                ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE)
                state_tex[ping].use(location=0)
                plate_tex.use(location=1)
                set_uniform(
                    particle_draw, "u_point_size", max(2.6, side / 210.0)
                )
                particle_vao.render(moderngl.POINTS, vertices=grain_count)
            ctx.disable(moderngl.BLEND)
            ctx.blend_func = moderngl.DEFAULT_BLENDING

            # Composite the trail layer over the field, under the overlays.
            ctx.screen.use()
            ctx.viewport = (ox, oy, side, side)
            trail_tex.use(location=0)
            ctx.enable(moderngl.BLEND)
            overlay_vao.render(moderngl.TRIANGLES)
            ctx.disable(moderngl.BLEND)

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

            # Left stack: EQ meter strip (about 1/5 of the square height)
            # sits directly above the color panel at the square's left edge.
            if ui_state < 2:
                eq_h = max(80, side // 5)
                if eq_x >= 0:
                    ctx.viewport = (eq_x, oy + CP_H + 2 * EQ_PAD, EQ_W, eq_h)
                    wanted_eq = (EQ_W * SS, eq_h * SS)
                    if wanted_eq != eq_tex_size:
                        eq_tex = ctx.texture(wanted_eq, 4)
                        eq_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
                        eq_tex_size = wanted_eq
                    eq_panel.ensure_size(EQ_W, eq_h)
                    eq_tex.write(eq_panel.render(features.spectrum, dt))
                    eq_tex.use(location=0)
                    overlay_vao.render(moderngl.TRIANGLES)
                if cp_x >= 0:
                    ctx.viewport = (cp_x, oy + EQ_PAD, CP_W, CP_H)
                    wanted_cp = (CP_W * SS, CP_H * SS)
                    if wanted_cp != cp_tex_size:
                        cp_tex = ctx.texture(wanted_cp, 4)
                        cp_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
                        cp_tex_size = wanted_cp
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
