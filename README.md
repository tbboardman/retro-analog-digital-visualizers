# retro-analog-digital-visualizers

A collection of retro-styled analog/digital audio visualizers. Each visualizer is
prototyped on PC first, then ported to run on a Raspberry Pi or ESP32
microcontroller driving a small display.

## Roadmap

1. **PC prototyping** — each visualizer is a self-contained Python app
   (pygame + ModernGL) with a square 600×600 window, live audio analysis, and
   on-screen controls for tuning the effect in real time.
2. **Raspberry Pi** — the Python prototypes port to a Pi driving a small SPI,
   DSI, or HDMI display, with physical rotary encoders/buttons on GPIO
   replacing the virtual HUD.
3. **ESP32** — selected visualizers get reimplemented in C/C++
   (Arduino or ESP-IDF, or MicroPython where fast enough) for small TFT
   displays (e.g. ILI9341 / ST7789), using on-device FFT of microphone or
   line-in audio via I2S/ADC.

## Visualizers

| Directory | Description | Status |
| --- | --- | --- |
| [`cymatics-visualizer/`](cymatics-visualizer/README.md) | Square cymatics shader — Chladni standing-wave nodes, harmonic-overtone blending, and procedural sand-grain texture reacting to live audio | PC prototype |

More visualizers will be added as sibling directories. See each subdirectory's
README for setup and controls.

## Conventions for new visualizers

To keep ports feasible, each visualizer should follow the pattern established
by `cymatics-visualizer`:

- **Self-contained directory** with its own `README.md`, `requirements.txt`,
  and entry point (`main.py`).
- **Square framebuffer** (600×600 on PC) so layouts map cleanly onto small
  square displays.
- **Hardware-agnostic control state** — knobs stay normalized to `[0.0, 1.0]`
  and modes stay integer indices, so GPIO encoders on a Pi or buttons on an
  ESP32 can drive the same API without touching rendering or audio code.
- **Audio features as plain data** — FFT band energies and peak frequencies
  passed as normalized floats, so the Pi/ESP32 can substitute its own capture
  pipeline (I2S mic, ADC) for the desktop loopback source.
- **Shader-first rendering** on PC; on ESP32 the same math gets ported to
  integer-friendly C++ fragment computation.

## Running a visualizer (PC)

All visualizers share a single virtual environment at the repo root. From the
repo root (requires Python 3.11+):

```powershell
python -m venv .venv                     # once
.\.venv\Scripts\Activate.ps1             # each new terminal
pip install -r <visualizer>\requirements.txt
cd <visualizer>
python main.py
```

If `Activate.ps1` is blocked, run
`Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` once, or
invoke `.\.venv\Scripts\python.exe` directly instead of activating.

Each prototype captures system audio via loopback (WASAPI on Windows) and falls
back to a synthetic test tone when no audio is available.
