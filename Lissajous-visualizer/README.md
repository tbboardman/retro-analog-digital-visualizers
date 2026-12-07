# Filtered Lissajous Oscilloscope Visualizer

A standalone Python 3.11+ prototype of an X-Y oscilloscope. It takes the
system's stereo output, bandpass-filters it around a frequency you dial in,
and draws the left channel on X and the right channel on Y as a glowing CRT
beam with phosphor afterglow. It uses the same window layout and panel
style as `cymatics-visualizer`, but it is fully independent of that code.

## Features

- Pygame + ModernGL window at 60 FPS. The square viewport is 600×600
  minimum and resizable, with F11 for fullscreen.
- Windows WASAPI stereo `(L, R)` loopback capture through `soundcard`. A
  phase-continuous stereo harmonic test tone (3:2 ratio, slowly detuned)
  takes over when `T` is pressed or loopback stays silent.
- Stateful 2nd-order Butterworth bandpass (`scipy.signal.butter` +
  `sosfilt`, persistent `zi`). Each frame only filters the samples that
  arrived since the last frame, so sweeping Freq/Q never clicks.
- IIR quadrature network (90° all-pass pair) so a mono mix opens into
  ellipses and knots instead of collapsing onto the diagonal. The rotation
  angle is driven by the music itself — it spins with loudness punch rather
  than sitting at a static phase offset.
- Auto-gain normalization that outputs the latest 512 `(x, y)` beam points.
  The point window stretches to cover about 2.5 periods of the filter
  center, so low notes still draw complete figures.
- GPU beam shader (`shaders/lissajous.glsl`) with anti-aliased `sdSegment`
  strokes and beam-velocity brightness (slow turnarounds glow brighter).
  It adds an exponential phosphor halo, a persistent trail FBO, CRT
  vignette and film grain.
- Left 24-band EQ strip with the current bandpass window highlighted in
  cyan, plus a Color & Gradient panel.

## Setup on Windows

Use the shared virtual environment at the repository root, described in
the root `README.md`:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r Lissajous-visualizer\requirements.txt
cd Lissajous-visualizer
python main.py
```

## Controls

| Input | Action |
| --- | --- |
| `H` | Cycle UI: status + panels → panels only → visualizer only |
| `T` / TEST TONE button | Toggle synthetic stereo test tone |
| `F11` | Toggle fullscreen |
| `Esc` | Quit |
| Drag knob vertically | Adjust value (`Shift` = fine) |
| Mouse wheel on a knob | Step value (`Shift` = fine) |
| Double-click a knob | Reset to 0.5 |
| Drag on a color wheel | Pick hue (angle) and saturation (radius) |
| Double-click a color wheel | Reset that color |

Synth rail knobs:

| Knob | Effect |
| --- | --- |
| **Freq** | Bandpass center, 40 Hz – 4 kHz (log) |
| **Filter Q** | 0.5 (wide, several harmonics → knotted figures) to 30 (narrow, one note → clean ellipse) |
| **Phase/Width** | Rotation *rate*, not a static angle. The figure rotates continuously, gated by the music's punch (short-term loudness vs. its running average): loud passages spin it up, quiet passages let it settle. 0° = frozen, 90° = up to 180°/s on loud hits |
| **Amp** | X-Y deflection scale, multiplied live by the volume dynamics — the beam breathes out on loud hits and pulls in during quiet passages |
| **Beam Focus** | Low = soft phosphor bloom + film grain; high = razor-sharp beam core |
| **Persistence** | Phosphor afterglow decay |
| **Smooth** | Filter-sweep glide, auto-gain release, and envelope/EQ smoothing |
| **Dim** | Master CRT brightness |

Color panel modes: **SOLID** (Color A only), **GRADIENT** (Color A core,
Color B halo), **AUDIO SHIFT** (crossfades A → B as the filtered band gets
louder relative to the full mix).

## Architecture

```text
main.py               window/layout, event loop, panels, two-pass rendering
audio_engine.py       loopback capture, test tone, bandpass + quadrature DSP, AGC, EQ FFT
controls.py           normalized ControlState + knob -> Hz / Q / degrees mappings
shaders/lissajous.glsl
  pass 0: beam path from a 512x1 float texture -> RGBA16F trail (core, halo)
  pass 1: palette, hot core, grain, vignette, dimmer
```

`controls.py` has no pygame dependency. Knobs stay in `[0.0, 1.0]`, so GPIO
encoders can drive `controls.adjust_knob(i, delta)` directly on a Pi port.

## Notes

- The beam pass checks every pixel against all 511 segments. That is cheap
  on a discrete GPU but slow on integrated or software OpenGL. Shrinking
  the window or hiding the panels (`H`) reduces the load.
- The quadrature pair stays within 1° of 90° from 40 Hz to 4 kHz, so a pure
  tone at Phase 90° draws a clean circle.
