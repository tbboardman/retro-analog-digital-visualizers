# Square Cymatics Audio Visualizer Prototype

A modular Python 3.11+ desktop prototype for a square hardware audio visualizer. It renders a 600×600 ModernGL shader visualization at 60 FPS while analyzing live system audio.

## Features

- Pygame + ModernGL square window at 60 FPS — 600×600 minimum, resizable, F11 fullscreen; the visualizer always renders into the largest centered square
- Mode 1 dynamic cymatics shader: Chladni standing-wave nodes, harmonic-overtone blending, and procedural sand-grain texture
- Five shader modes total (`active_mode` 0–4); index 1 is the primary dynamic cymatics mode
- WASAPI system-audio loopback capture on Windows through `soundcard`
- Automatic synthetic test-tone fallback if loopback capture is unavailable or silent
- Real-time FFT features:
  - smoothed RMS energy for sub/bass 20–150 Hz, mid 150–2000 Hz, high 2000–12000 Hz
  - top three dominant Hanning-windowed frequency peaks
- Hardware-independent normalized control state ready for Raspberry Pi GPIO rotary encoders
- Always-visible side rail with DAW-style knobs (fluted caps, tick arc, soft shadows) and a mode selector; `H` toggles the in-view status overlay

## Setup on Windows

This repo uses one shared virtual environment at the repository root, so every
visualizer installs into the same `.venv`. You only create it once.

1. Install Python 3.11 or newer from <https://www.python.org/downloads/>.
2. Open PowerShell at the **repository root** (the folder containing this
   file's parent directory, i.e. `retro-analog-digital-visualizers`).
3. Create the shared virtual environment and activate it:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   A virtual environment is an isolated bubble for Python packages — it keeps
   this project's libraries out of your global Python install. Activating it
   puts the venv's `python` and `pip` first on your PATH for that terminal
   session (your prompt gets a `(.venv)` prefix). You re-run just the
   `Activate.ps1` line each time you open a new terminal.

   If `Activate.ps1` is blocked by the execution policy, allow local scripts
   once with
   `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`, or
   skip activation entirely and call the venv interpreter directly:
   `.\.venv\Scripts\python.exe`.

4. Install this visualizer's dependencies:

   ```powershell
   python -m pip install --upgrade pip
   pip install -r cymatics-visualizer\requirements.txt
   ```

5. Start Spotify or another audio source, then run:

   ```powershell
   cd cymatics-visualizer
   python main.py
   ```

The app uses `soundcard` loopback capture, so it listens to system output rather than a microphone. No Spotify API credentials are required.

## Controls

| Input | Action |
| --- | --- |
| `H` | Cycle UI: status + knobs → knobs only → visualizer only |
| `T` | Toggle synthetic test tone |
| `F11` | Toggle fullscreen |
| `Esc` | Quit |
| `0`–`4` | Select shader mode directly |
| Drag knob vertically | Adjust value |
| `Shift` + drag | Fine-tune value |
| Mouse wheel on a knob | Step value (hold `Shift` for fine steps) |
| Double-click a knob | Reset to 0.5 |
| Click mode button | Cycle modes |

HUD knobs:

1. **Grains** — procedural sand density, size, and settling intensity
2. **Hz Scale** — scaling between dominant frequencies and spatial pattern order
3. **Chladni/Harm** — blend between Chladni nodal geometry and harmonic overtone interference
4. **Smooth** — audio response smoothing; higher values slow down attack/release on the FFT bands and glide peak-frequency changes

## Architecture

```text
main.py
  pygame window/event loop, ModernGL program management, HUD interaction

audio_engine.py
  threaded loopback recorder, synthetic fallback, FFT analysis, band smoothing

controls.py
  normalized input state independent of pygame/UI implementation

shaders/cymatics.glsl
  GPU fragment shader for cymatics and alternate visual modes
```

## Hardware-control migration path

`controls.py` is deliberately independent of pygame. Physical Raspberry Pi controls can reuse the same API:

```python
controls.adjust_knob(1, encoder_delta * 0.01)
controls.set_mode(button_mode)
```

`knob_1` through `knob_4` always remain normalized in `[0.0, 1.0]`, while `active_mode` remains an integer in `0–4`. This lets GPIO rotary-encoder polling or interrupts replace the virtual HUD without changing audio or shader code.

## Troubleshooting

- If the window opens but the HUD says `TEST TONE`, loopback capture was unavailable or silent. The app returns to loopback automatically when captured audio reappears; you can also press `T` manually.
- On Windows, verify that a playback device is enabled and that audio is audible. `soundcard` uses the default speaker for WASAPI loopback.
- Linux audio-server loopback support varies by PulseAudio/PipeWire configuration; the synthetic mode still allows shader and UI development.
- If your system only has compatibility OpenGL drivers, update the GPU driver first. The app requests an OpenGL 3.3 core context.
