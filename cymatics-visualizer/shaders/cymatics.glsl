#version 330 core

uniform vec2 u_resolution;
uniform vec2 u_origin;      // viewport offset in pixels (letterboxing)
uniform float u_time;
uniform vec3 u_bands;       // x: sub/bass, y: mid, z: high, all normalized
uniform vec3 u_peaks;       // top FFT peak frequencies in Hz
uniform float u_grain;      // knob 1: grain density/size
uniform float u_drive_hz;   // knob 2: plate drive frequency in Hz (40-4000)
uniform float u_chladni;    // knob 3: Chladni field gain
uniform float u_harm;       // knob 6: harmonic field gain
uniform float u_amp;        // knob 7: ribbon thickness/intensity
uniform float u_sharp;      // knob 8: ribbon edge crisp <-> film grain
uniform int u_mode;
uniform float u_particles;  // 1.0 = real GPU grains replace procedural sand
uniform float u_dim;        // knob 5: plate brightness dimmer

out vec4 f_color;

const float PI = 3.141592653589793;

float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

// Interleaved Gradient Noise at native pixel scale: high-entropy and fully
// decorrelated between neighbors, so grain reads organic with zero
// diagonal banding or blocky camo.
float ign(vec2 px) {
    return fract(52.9829189 * fract(dot(px, vec2(0.06711056, 0.00583715))));
}

float noise2(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(hash12(i), hash12(i + vec2(1.0, 0.0)), u.x),
        mix(hash12(i + vec2(0.0, 1.0)), hash12(i + vec2(1.0, 1.0)), u.x),
        u.y
    );
}

float fbm(vec2 p) {
    float v = 0.0;
    float a = 0.5;
    for (int i = 0; i < 4; i++) {
        v += a * noise2(p);
        p = p * 2.03 + 17.17;
        a *= 0.5;
    }
    return v;
}

float chladni(vec2 p, float n, float m, float phase) {
    vec2 q = p + phase * vec2(
        sin(u_time * 0.71 + p.y * 2.1),
        cos(u_time * 0.53 + p.x * 1.7)
    );
    return cos(PI * n * q.x) * cos(PI * m * q.y)
         + cos(PI * m * q.x) * cos(PI * n * q.y);
}

float harmonic_field(vec2 p, float hz) {
    float field = 0.0;
    float norm = 0.0;
    for (int harmonic = 1; harmonic <= 5; harmonic++) {
        float h = float(harmonic);
        float drive = max(hz, 40.0) * h * 0.002;
        float cross_terms = sin(PI * drive * p.x + u_time * (0.35 + 0.08 * h))
                          * sin(PI * (drive + 0.31 * h) * p.y - u_time * 0.23);
        field += cross_terms / h;
        norm += 1.0 / h;
    }
    return field / max(norm, 0.0001);
}

void main() {
    vec2 frag = gl_FragCoord.xy - u_origin;
    vec2 p = (2.0 * frag - u_resolution) / min(u_resolution.x, u_resolution.y);
    float radius = length(p);

    float bass = clamp(u_bands.x, 0.0, 1.0);
    float mid = clamp(u_bands.y, 0.0, 1.0);
    float high = clamp(u_bands.z, 0.0, 1.0);
    float energy = clamp(0.48 * bass + 0.34 * mid + 0.24 * high, 0.0, 1.0);

    // The frequency dial drives the plate like a real oscillator: higher
    // frequencies excite higher-order modes. The audio's dominant pitch
    // detunes it a few percent, so the figure morphs with the music around
    // the dialed frequency. High-order figures are finer, so every audio
    // wobble term scales up with mode order to stay visible.
    float hz = u_drive_hz;
    float t_peak = clamp(log(max(u_peaks.x, 40.0) / 40.0) / log(100.0), 0.0, 1.0);
    float t_dial = clamp(log(hz / 40.0) / log(100.0), 0.0, 1.0);
    float wob = 0.6 + 0.9 * t_dial;
    float t = t_dial + 0.3 * wob * (t_peak - 0.5);
    hz = 40.0 * pow(100.0, t);
    float n = 1.0 + t * 6.0;
    float m = 2.5 + t * 7.0;

    float motion_phase = (0.018 * bass + 0.008 * mid) * wob;
    float ch = chladni(p, n, m, motion_phase);
    float harm = harmonic_field(p, hz);
    // Independent gains: both knobs at zero leaves a dead, dark plate.
    float field = ch * u_chladni + harm * u_harm;
    float presence = clamp(u_chladni + u_harm, 0.0, 1.0);

    // Audio compression makes nodal lines breathe instead of merely fading.
    field += 0.22 * bass * wob * sin(PI * radius * (4.0 + 5.0 * mid) - u_time * 3.2);
    field /= 1.0 + 0.28 * energy;

    // Amp knob: ribbon thickness and glow independent of track volume, so
    // quiet songs still produce bold figures. Sharp/Grain knob: 0 = tight
    // razor edge, 0.5 = soft smoked glow, 1 = wide feather + film grain.
    float amp = mix(0.45, 1.9, u_amp);
    float feather = mix(0.45, 2.2, u_sharp);
    float line_width = mix(0.035, 0.16, energy) * mix(0.75, 1.4, u_grain)
                     * amp * feather;
    float nodal = 1.0 - smoothstep(0.0, line_width, abs(field));
    float antinode = smoothstep(0.18, 0.85, abs(field));

    // Procedural sand: dense small grains preferentially settle around nodes.
    // Gated by the Grains knob so knob_1 = 0 leaves a perfectly clean ribbon.
    float grain_gate = smoothstep(0.0, 0.05, u_grain);
    float grain_scale = mix(85.0, 260.0, u_grain);
    vec2 advected = p * grain_scale + 2.0 * vec2(cos(u_time * 0.31), sin(u_time * 0.27));
    float granular = noise2(advected);
    granular = pow(granular, mix(8.0, 3.0, u_grain));
    float sand = granular * (0.22 + 1.7 * nodal) * (0.35 + 0.9 * energy);
    sand *= mix(1.0, 0.08, clamp(u_particles, 0.0, 1.0)) * grain_gate;

    // Fine high-frequency sparkle follows the high band.
    float sparkle = step(0.986 - 0.018 * high, hash12(floor(advected * 2.7) + floor(u_time * 18.0)));
    sand += sparkle * high * nodal * 1.8 * grain_gate;

    vec3 deep_blue = vec3(0.012, 0.018, 0.045);
    vec3 cyan = vec3(0.08, 0.72, 1.00);
    vec3 amber = vec3(1.00, 0.57, 0.16);
    vec3 violet = vec3(0.50, 0.22, 0.92);

    float hue_mix = clamp(0.25 + 0.75 * fract((u_peaks.x + u_peaks.y) * 0.0009 + u_time * 0.025), 0.0, 1.0);
    vec3 line_color = mix(cyan, amber, hue_mix);
    line_color = mix(line_color, violet, 0.45 * u_harm);

    // Real grains carry the detail once particles are active, so the
    // procedural sand and line/antinode glows recede to faint ghosts.
    float ghost = mix(1.0, 0.30, clamp(u_particles, 0.0, 1.0));
    float nodal_gain = mix(0.5, 1.7, u_amp);
    vec3 color = deep_blue;
    color += line_color * sand;
    color += line_color * nodal * (0.15 + 0.8 * bass) * ghost * nodal_gain;
    color += vec3(0.15, 0.35, 0.75) * antinode * mid * 0.18 * ghost;
    color += vec3(0.9, 0.35, 0.1) * pow(max(0.0, 1.0 - radius), 2.8) * high * 0.22;

    if (u_mode == 0) {
        // Sparse monochrome plates.
        float mono = nodal * (0.4 + 0.8 * energy) + sand * 0.35;
        color = vec3(0.015) + mono * vec3(0.7, 0.78, 0.82);
    } else if (u_mode == 2) {
        // Radial cymatics variant emphasizing bass-driven rings.
        float rings = 1.0 - smoothstep(0.0, 0.08 + 0.08 * bass, abs(sin(radius * PI * (7.0 + 14.0 * mid) - u_time * 2.2 + field)));
        color = deep_blue + rings * mix(cyan, amber, mid) * (0.18 + energy) + sand * line_color * 0.65;
    } else if (u_mode == 3) {
        // Interference-heavy variant driven harder by overtone structure.
        float interference = sin(PI * (n + 1.0) * p.x + field) * sin(PI * (m + 1.0) * p.y - field);
        float lines = 1.0 - smoothstep(0.0, line_width * 0.8, abs(interference));
        color = deep_blue + lines * violet * (0.25 + 1.1 * high) + sand * amber;
    } else if (u_mode == 4) {
        // Oscilloscope-like diagnostic mode, still shader-only.
        float trace_y = 0.34 * sin(p.x * 9.0 + u_time * (2.0 + 5.0 * mid)) * (0.25 + bass)
                      + 0.14 * sin(p.x * 31.0 - u_time * 4.0) * high;
        float trace = 1.0 - smoothstep(0.0, 0.018 + 0.025 * high, abs(p.y - trace_y));
        color = deep_blue + trace * cyan * (0.25 + energy) + nodal * violet * 0.25 + sand * amber * 0.4;
    }

    // Both gain knobs at zero means no field energy reaches the panel: the
    // plate fades to black so only the backdrop remains.
    color *= mix(0.10, 1.0, presence);

    // Screen-space film grain: two offset IGN samples form a triangular
    // distribution centered at 0, plus slightly offset R/B samples for
    // subtle chroma variation. Strongest across the ribbon's mid-tone glow
    // (nodal * (1 - 0.5*nodal)), with a faint wash over the dark plate.
    vec2 px = gl_FragCoord.xy + vec2(u_time * 61.0, u_time * 83.0);
    float g1 = ign(px);
    float g2 = ign(px + vec2(17.0, 29.0));
    float grain_r = g1 - ign(px + vec2(31.0, 7.0));
    float grain_g = g1 - g2;
    float grain_b = g2 - ign(px + vec2(11.0, 43.0));
    float gmask = u_sharp * nodal * (1.0 - 0.5 * nodal) + 0.2;
    color += vec3(grain_r, grain_g, grain_b) * gmask * (0.04 + 0.05 * u_sharp);

    // Vignette keeps the square output clean; all surface texture now comes
    // from the screen-pixel triangular film grain above.
    float vignette = smoothstep(1.42, 0.28, radius);
    color *= vignette;
    color = pow(color, vec3(0.86));

    // Dimmer: quadratic curve so the low end fades smoothly to black. The GPU
    // grains render on top in a later pass and stay lit regardless.
    color *= u_dim * u_dim;

    f_color = vec4(color, 1.0);
}
