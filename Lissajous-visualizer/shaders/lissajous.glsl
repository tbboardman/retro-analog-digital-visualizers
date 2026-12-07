#version 330 core

// Two passes share this program, selected by u_pass:
//   pass 0 (beam):      draws this frame's 512-point beam path and adds it to
//                       the decayed previous frame -> phosphor trail_fbo.
//                       R = beam core energy, G = phosphor halo energy.
//   pass 1 (composite): colors the trail with the Color Panel palette and
//                       applies CRT vignette, film grain and the dimmer.

uniform int u_pass;
uniform vec2 u_resolution;   // square viewport side in pixels (x == y)
uniform float u_time;

uniform sampler2D u_trail;   // previous accumulated phosphor (RGBA16F)
uniform sampler2D u_points;  // POINT_COUNT x 1 float texture of (x, y) in [-1, 1]
uniform int u_count;         // valid points in u_points

uniform float u_amp;         // knob 4: X-Y deflection scale
uniform float u_focus;       // knob 5: 0 = soft bloom + grain, 1 = razor beam
uniform float u_decay;       // knob 6 -> per-frame phosphor retention
uniform float u_overdraw;    // how many times the window retraces the figure
uniform float u_mean_len;    // mean segment length in point units (pre-amp)
uniform float u_dim;         // knob 8: master brightness

uniform vec3 u_col_a;
uniform vec3 u_col_b;
uniform int u_col_mode;      // 0 = SOLID, 1 = GRADIENT, 2 = AUDIO SHIFT
uniform float u_level;       // 0..1 filtered-band envelope (AUDIO SHIFT)

in vec2 v_uv;
out vec4 f_color;

float sdSegment(vec2 p, vec2 a, vec2 b, out float len) {
    vec2 pa = p - a;
    vec2 ba = b - a;
    float bb = dot(ba, ba);
    len = sqrt(bb);
    float h = clamp(dot(pa, ba) / max(bb, 1e-12), 0.0, 1.0);
    return length(pa - ba * h);
}

float ign(vec2 px) {
    return fract(52.9829189 * fract(dot(px, vec2(0.06711056, 0.00583715))));
}

vec2 beam_point(int i, float scale) {
    return texelFetch(u_points, ivec2(i, 0), 0).xy * scale;
}

vec4 beam_pass() {
    vec2 p = v_uv * 2.0 - 1.0;
    float px = 2.0 / u_resolution.x;

    float scale = mix(0.18, 1.15, u_amp) * 0.92;
    float core_w = max(mix(0.011, 0.0022, u_focus), 0.9 * px);
    float halo_w = mix(0.065, 0.018, u_focus);
    float cutoff = 7.0 * halo_w;
    float c_core = 1.7725 * core_w;     // sqrt(pi) * gaussian width
    float c_halo = 2.0 * halo_w;        // integral of exp(-|s|/w) along a line
    float mean_len = max(u_mean_len * scale, 1e-5);

    // Beam-velocity modulation: the beam deposits energy proportional to the
    // time it spends near a pixel. Each segment is one sample interval, so a
    // short segment (slow beam at a turnaround) glows brighter than a long
    // one (fast sweep). Weights are normalized so an average-speed trace
    // lands near 1.0 for a single pass of the figure.
    float core = 0.0;
    float halo = 0.0;
    vec2 a = beam_point(0, scale);
    for (int i = 1; i < u_count; i++) {
        vec2 b = beam_point(i, scale);
        float len;
        float d = sdSegment(p, a, b, len);
        a = b;
        if (d > cutoff) continue;
        float w_core = mean_len / max(len, c_core);
        float w_halo = mean_len / max(len, c_halo);
        float k = d / core_w;
        core += w_core * exp(-k * k);
        halo += w_halo * exp(-d / halo_w);
    }
    float norm = 1.0 / max(u_overdraw, 1.0);
    core *= norm;
    halo *= norm * 0.35;

    vec2 prev = texture(u_trail, v_uv).rg;
    return vec4(prev * u_decay + vec2(core, halo), 0.0, 1.0);
}

vec4 composite_pass() {
    vec2 p = v_uv * 2.0 - 1.0;
    vec2 e = texture(u_trail, v_uv).rg;

    // Exponential tone mapping keeps overlapping retraces from clipping.
    float core = 1.0 - exp(-1.3 * e.r);
    float bloom = mix(1.0, 0.25, u_focus);
    float halo = (1.0 - exp(-0.9 * e.g)) * bloom;

    vec3 core_col;
    vec3 halo_col;
    if (u_col_mode == 0) {
        core_col = u_col_a;
        halo_col = u_col_a;
    } else if (u_col_mode == 1) {
        core_col = u_col_a;
        halo_col = u_col_b;
    } else {
        vec3 pal = mix(u_col_a, u_col_b, clamp(u_level, 0.0, 1.0));
        core_col = pal;
        halo_col = pal;
    }

    vec3 color = vec3(0.010, 0.016, 0.022);
    color += halo_col * halo;
    color += core_col * core;
    // Hot center: the brightest, slowest parts of the trace saturate toward
    // white like an overdriven phosphor.
    color += vec3(1.0) * pow(core, 3.0) * mix(0.25, 0.55, u_focus);

    // Analog film grain fades in as the beam is defocused.
    float grain_amt = mix(0.07, 0.008, u_focus);
    vec2 gp = gl_FragCoord.xy + vec2(u_time * 61.0, u_time * 83.0);
    float g1 = ign(gp);
    float g2 = ign(gp + vec2(17.0, 29.0));
    vec3 grain = vec3(g1 - ign(gp + vec2(31.0, 7.0)), g1 - g2,
                      g2 - ign(gp + vec2(11.0, 43.0)));
    color += grain * grain_amt * (0.25 + 0.75 * halo + 0.5 * core);

    // CRT vignette: rounded-square falloff toward the tube corners.
    vec2 q = abs(p);
    float r = pow(pow(q.x, 4.0) + pow(q.y, 4.0), 0.25);
    float vignette = smoothstep(1.32, 0.55, r) * (0.92 + 0.08 * (1.0 - dot(p, p) * 0.5));
    color *= vignette;
    color = pow(max(color, 0.0), vec3(0.86));
    color *= u_dim * u_dim;
    return vec4(color, 1.0);
}

void main() {
    f_color = (u_pass == 0) ? beam_pass() : composite_pass();
}
