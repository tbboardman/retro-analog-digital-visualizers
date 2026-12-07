"""Stereo loopback capture and Lissajous beam-path extraction.

On Windows, soundcard's WASAPI loopback captures system output (for example
Spotify playback) as stereo (L, R) frames. Each frame of the visualizer pulls
only the samples that arrived since the previous frame and streams them
through stateful filters, so filter state carries across frame boundaries
and sweeping the bandpass never clicks:

    raw (L, R) -> Butterworth bandpass (sosfilt, persistent zi)
               -> IIR quadrature network (I = 0 deg, Q = -90 deg per channel)
               -> X = L_I,  Y = cos(phi) * R_I + sin(phi) * R_Q
               -> auto-gain -> latest 512 (x, y) beam points

With phi = 90 deg a mono mix (L == R) opens from a flat diagonal into a
circle/ellipse instead of collapsing onto a line. A synthetic stereo
harmonic tone replaces loopback when T is pressed or loopback is silent.
"""

from __future__ import annotations

import math
import threading
import time
import warnings
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy.signal import butter, sosfilt

try:  # soundcard is platform-dependent enough that import failure is possible.
    import soundcard as sc
except Exception:  # pragma: no cover - depends on host audio stack
    sc = None


SPECTRUM_BINS = 24
POINT_COUNT = 512

# Olli Niemitalo's 90-degree phase-difference all-pass pair: two chains of
# four 2nd-order all-pass sections H(z) = (a^2 - z^-2) / (1 - a^2 z^-2).
# Chain I (plus a one-sample delay) and chain Q stay ~90 deg apart from
# about 0.002*fs to 0.498*fs (~100 Hz - 23.9 kHz at 48 kHz) within ~0.7 deg,
# drifting to ~6 deg off at 40 Hz — a slightly squashed circle, never a line.
_HILBERT_I = (0.6923878, 0.9360654322959, 0.9882295226860, 0.9987488452737)
_HILBERT_Q = (0.4021921162426, 0.8561710882420, 0.9722909545651, 0.9952884791278)


def _allpass_sos(coeffs: tuple[float, ...]) -> np.ndarray:
    rows = []
    for a in coeffs:
        a2 = a * a
        rows.append([a2, 0.0, -1.0, 1.0, 0.0, -a2])
    return np.asarray(rows, dtype=np.float64)


@dataclass
class AudioFeatures:
    """Feature bundle consumed by the renderer."""

    points: np.ndarray = field(
        default_factory=lambda: np.zeros((POINT_COUNT, 2), dtype=np.float32)
    )
    spectrum: tuple[float, ...] = ()
    band_level: float = 0.0       # 0..1 envelope of the filtered band
    center_hz: float = 400.0      # smoothed (gliding) filter center
    q: float = 3.0                # smoothed (gliding) filter Q
    band_edges: tuple[float, float] = (0.0, 0.0)
    periods_shown: float = 1.0    # filter-center periods inside the point window
    auto_gain: float = 1.0
    amp_mod: float = 1.0          # volume-driven deflection multiplier (~1 at steady loudness)
    phase_deg: float = 0.0        # audio-driven quadrature rotation, degrees
    synthetic: bool = False
    capture_available: bool = False
    capture_error: str = ""


class AudioEngine:
    """Threaded stereo loopback capture plus streaming bandpass/quadrature DSP."""

    RAW_RING = 1 << 16            # stereo frames kept from the capture thread
    OUT_RING = 1 << 14            # filtered (x, y) frames kept for the beam
    MAX_STEP = 1 << 14            # max new frames processed per update

    def __init__(
        self,
        sample_rate: int = 48_000,
        fft_size: int = 4096,
        block_size: int = 480,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.fft_size = int(fft_size)
        self.block_size = int(block_size)

        self._raw = np.zeros((self.RAW_RING, 2), dtype=np.float32)
        self._raw_total = 0
        self._read_total = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._capture_available = False
        self._capture_error = "capture thread not started"

        self._test_tone = False
        self._auto_test_tone = False
        self._silence_started_at: Optional[float] = None
        self._synth_start = time.monotonic()
        self._synth_total = 0
        self._synth_phase = np.zeros(2, dtype=np.float64)  # fundamental L, R

        # Mono history for the EQ strip FFT, and the filtered beam history.
        self._mono = np.zeros(self.fft_size, dtype=np.float32)
        self._out = np.zeros((self.OUT_RING, 2), dtype=np.float32)

        # Filter state: bandpass zi per channel; quadrature zi for L_I, R_I, R_Q.
        self._fc = 400.0
        self._q = 3.0
        self._sos_key: tuple[float, float] | None = None
        self._bp_sos = self._design_bandpass(self._fc, self._q)
        self._bp_zi = np.zeros((self._bp_sos.shape[0], 2, 2), dtype=np.float64)
        self._hil_i = _allpass_sos(_HILBERT_I)
        self._hil_q = _allpass_sos(_HILBERT_Q)
        self._zi_li = np.zeros((4, 2), dtype=np.float64)
        self._zi_ri = np.zeros((4, 2), dtype=np.float64)
        self._zi_rq = np.zeros((4, 2), dtype=np.float64)
        self._delay = np.zeros(2, dtype=np.float64)   # one-sample delay on chain I

        self._band_env = 0.0
        self._raw_env = 1e-3
        self._raw_env_slow = 1e-3
        self._auto_phase = math.pi / 2.0   # start fully open (circle for a pure tone)
        self._amp_mod = 1.0
        self._last_update_t: Optional[float] = None
        self._agc_env = 0.05
        self._band_level = 0.0
        self.auto_gain = 1.0
        self.smoothing = 0.35

        self._spectrum_state = np.zeros(SPECTRUM_BINS, dtype=np.float32)
        self._spec_level = 0.3
        self._window = np.hanning(self.fft_size).astype(np.float32)
        self._freqs = np.fft.rfftfreq(self.fft_size, 1.0 / self.sample_rate)
        self.spectrum_edges = np.geomspace(30.0, 14000.0, SPECTRUM_BINS + 1)
        self._spec_masks = [
            (self._freqs >= lo) & (self._freqs < hi)
            for lo, hi in zip(self.spectrum_edges[:-1], self.spectrum_edges[1:])
        ]
        self._spec_tilt = np.linspace(1.0, 1.7, SPECTRUM_BINS).astype(np.float32)

    # ------------------------------------------------------------------ state

    @property
    def capture_available(self) -> bool:
        return self._capture_available

    @property
    def capture_error(self) -> str:
        return self._capture_error

    @property
    def test_tone_enabled(self) -> bool:
        return self._test_tone

    def toggle_test_tone(self) -> bool:
        self._test_tone = not self._test_tone
        self._auto_test_tone = False
        self._silence_started_at = None
        self._resync_synth()
        return self._test_tone

    def _resync_synth(self) -> None:
        now = time.monotonic() - self._synth_start
        self._synth_total = int(now * self.sample_rate)

    # ---------------------------------------------------------------- capture

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._capture_loop, name="loopback-capture", daemon=True
        )
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1.0)

    def _open_loopback_recorder(self):
        if sc is None:
            raise RuntimeError("soundcard is not installed or could not be imported")
        speaker = sc.default_speaker()
        if hasattr(speaker, "recorder"):
            try:
                return speaker.recorder(samplerate=self.sample_rate, channels=2)
            except TypeError:
                return speaker.recorder(samplerate=self.sample_rate)
            except Exception:
                pass
        loopback = sc.get_microphone(id=str(speaker.name), include_loopback=True)
        try:
            return loopback.recorder(samplerate=self.sample_rate, channels=2)
        except TypeError:
            return loopback.recorder(samplerate=self.sample_rate)

    def _capture_loop(self) -> None:
        warnings.filterwarnings("ignore", message="data discontinuity in recording")
        try:
            with self._open_loopback_recorder() as recorder:
                self._capture_available = True
                self._capture_error = ""
                while not self._stop.is_set():
                    frames = np.asarray(recorder.record(numframes=self.block_size))
                    self._append_capture(frames)
        except Exception as exc:  # pragma: no cover - host-audio dependent
            self._capture_available = False
            self._capture_error = str(exc)
            if not self._test_tone:
                self._test_tone = True
                self._resync_synth()

    def _append_capture(self, frames: np.ndarray) -> None:
        if frames.size == 0:
            return
        if frames.ndim == 1:
            frames = frames[:, None]
        if frames.shape[1] == 1:
            frames = np.repeat(frames, 2, axis=1)
        frames = np.asarray(frames[:, :2], dtype=np.float32)
        if len(frames) > self.RAW_RING:
            frames = frames[-self.RAW_RING :]
        count = len(frames)
        with self._lock:
            start = self._raw_total % self.RAW_RING
            first = min(count, self.RAW_RING - start)
            self._raw[start : start + first] = frames[:first]
            if first < count:
                self._raw[: count - first] = frames[first:]
            self._raw_total += count

    def _drain_capture(self) -> np.ndarray:
        """Stereo frames captured since the previous update (oldest first)."""
        with self._lock:
            total = self._raw_total
            count = min(total - self._read_total, self.MAX_STEP)
            self._read_total = total
            if count <= 0:
                return np.zeros((0, 2), dtype=np.float32)
            idx = (total - count + np.arange(count)) % self.RAW_RING
            return self._raw[idx].copy()

    # ------------------------------------------------------------- test tone

    def _synthetic_frames(self) -> np.ndarray:
        """Phase-continuous stereo harmonic tone for every sample due since last call.

        L carries a sawtooth-like harmonic series; R runs the same series at a
        3:2 ratio, detuned by a fraction of a hertz so the figure slowly
        rotates through its knot shapes. The fundamental glides across two
        octaves so every filter setting finds partials to lock onto.
        """
        target = int((time.monotonic() - self._synth_start) * self.sample_rate)
        count = target - self._synth_total
        if count <= 0:
            return np.zeros((0, 2), dtype=np.float32)
        if count > self.MAX_STEP:
            self._synth_total = target - self.MAX_STEP
            count = self.MAX_STEP
        n = self._synth_total + np.arange(count, dtype=np.float64)
        self._synth_total = target
        t = n / self.sample_rate

        f0 = 110.0 * 2.0 ** (1.0 + np.sin(2.0 * np.pi * 0.021 * t))
        f_l = f0
        f_r = 1.5 * f0 + 0.35
        step = 2.0 * np.pi / self.sample_rate
        ph_l = self._synth_phase[0] + np.cumsum(f_l * step)
        ph_r = self._synth_phase[1] + np.cumsum(f_r * step)
        self._synth_phase[0] = ph_l[-1] % (2.0 * np.pi)
        self._synth_phase[1] = ph_r[-1] % (2.0 * np.pi)

        left = np.zeros(count)
        right = np.zeros(count)
        for k in range(1, 9):
            left += np.sin(k * ph_l) / k
            right += np.sin(k * ph_r + 0.4 * k) / k
        pulse = 0.8 + 0.2 * np.sin(2.0 * np.pi * 0.6 * t)
        out = np.stack([left * pulse, right * pulse], axis=1) * 0.25
        return out.astype(np.float32)

    # ------------------------------------------------------------------- DSP

    def _design_bandpass(self, fc: float, q: float) -> np.ndarray:
        """2nd-order Butterworth bandpass with edges geometric around fc."""
        nyq = 0.5 * self.sample_rate
        half = 1.0 / (2.0 * q)
        root = math.sqrt(1.0 + half * half)
        lo = max(5.0, fc * (root - half))
        hi = min(nyq * 0.95, fc * (root + half))
        if hi <= lo * 1.001:
            hi = lo * 1.001
        self._edges = (lo, hi)
        return butter(2, [lo, hi], btype="bandpass", fs=self.sample_rate, output="sos")

    def _glide_filter(self, target_hz: float, target_q: float) -> None:
        """Glide center/Q in the log domain, then redesign keeping zi."""
        s = float(np.clip(self.smoothing, 0.0, 1.0))
        alpha = 0.6 - 0.55 * s
        self._fc = math.exp(
            math.log(self._fc) + alpha * (math.log(target_hz) - math.log(self._fc))
        )
        self._q = math.exp(
            math.log(self._q) + alpha * (math.log(target_q) - math.log(self._q))
        )
        key = (round(math.log(self._fc), 4), round(math.log(self._q), 4))
        if key != self._sos_key:
            self._sos_key = key
            self._bp_sos = self._design_bandpass(self._fc, self._q)

    def _process(self, frames: np.ndarray, phase_rad: float) -> np.ndarray:
        x = frames.astype(np.float64)
        band, self._bp_zi = sosfilt(self._bp_sos, x, axis=0, zi=self._bp_zi)
        left, right = band[:, 0], band[:, 1]

        li, self._zi_li = sosfilt(self._hil_i, left, zi=self._zi_li)
        ri, self._zi_ri = sosfilt(self._hil_i, right, zi=self._zi_ri)
        rq, self._zi_rq = sosfilt(self._hil_q, right, zi=self._zi_rq)
        # One-sample delay on chain I completes the 90-degree pair.
        li = np.concatenate(([self._delay[0]], li))
        ri = np.concatenate(([self._delay[1]], ri))
        self._delay[0], self._delay[1] = li[-1], ri[-1]
        li, ri = li[:-1], ri[:-1]

        xs = li
        ys = math.cos(phase_rad) * ri + math.sin(phase_rad) * rq
        return np.stack([xs, ys], axis=1).astype(np.float32)

    def _push(self, ring: np.ndarray, data: np.ndarray) -> None:
        n = len(data)
        if n == 0:
            return
        if n >= len(ring):
            ring[:] = data[-len(ring) :]
        else:
            ring[:-n] = ring[n:]
            ring[-n:] = data

    def _spectrum(self) -> np.ndarray:
        centered = self._mono - float(np.mean(self._mono))
        level = float(np.sqrt(np.mean(np.square(centered)) + 1e-12))
        alpha = 0.05 if level > self._spec_level else 0.004
        self._spec_level += alpha * (level - self._spec_level)
        gain = float(np.clip(0.32 / max(self._spec_level, 1e-4), 0.5, 25.0))
        mag = np.abs(np.fft.rfft(centered * gain * self._window))
        mag /= max(1.0, float(np.sum(self._window)) * 0.5)
        raw = np.asarray(
            [float(mag[m].mean()) if m.any() else 0.0 for m in self._spec_masks],
            dtype=np.float32,
        )
        normalized = 1.0 - np.exp(-raw * 14.0 * self._spec_tilt)
        s = float(np.clip(self.smoothing, 0.0, 1.0))
        attack = normalized > self._spectrum_state
        alpha_v = np.where(attack, 0.5 - 0.44 * s, 0.14 - 0.125 * s).astype(np.float32)
        self._spectrum_state += alpha_v * (normalized - self._spectrum_state)
        return np.clip(self._spectrum_state, 0.0, 1.0)

    def _update_automatic_fallback(self, captured: np.ndarray) -> None:
        """Test tone after sustained loopback silence; recover when audio returns."""
        if len(captured) == 0:
            return
        rms = float(np.sqrt(np.mean(np.square(captured)) + 1e-12))
        if self._auto_test_tone:
            if rms > 2.0e-4:
                self._test_tone = False
                self._auto_test_tone = False
                self._silence_started_at = None
            return
        if self._test_tone or not self._capture_available:
            return
        if rms > 2.0e-5:
            self._silence_started_at = None
            return
        now = time.monotonic()
        if self._silence_started_at is None:
            self._silence_started_at = now
        elif now - self._silence_started_at > 30.0:
            self._test_tone = True
            self._auto_test_tone = True
            self._silence_started_at = None
            self._resync_synth()

    def _beam_points(self) -> tuple[np.ndarray, float]:
        """Resample a window spanning ~2.5 filter periods to POINT_COUNT points."""
        span = int(np.clip(2.5 * self.sample_rate / self._fc, POINT_COUNT, self.OUT_RING))
        window = self._out[-span:]
        if span == POINT_COUNT:
            pts = window
        else:
            src = np.linspace(0.0, span - 1.0, POINT_COUNT)
            i0 = np.floor(src).astype(np.int64)
            i1 = np.minimum(i0 + 1, span - 1)
            frac = (src - i0)[:, None].astype(np.float32)
            pts = window[i0] * (1.0 - frac) + window[i1] * frac
        return pts, span * self._fc / self.sample_rate

    def update(
        self,
        center_hz: float = 400.0,
        q: float = 3.0,
        phase_deg: float = 45.0,
    ) -> AudioFeatures:
        captured = self._drain_capture()
        self._update_automatic_fallback(captured)
        frames = self._synthetic_frames() if self._test_tone else captured

        self._glide_filter(float(center_hz), float(q))
        s = float(np.clip(self.smoothing, 0.0, 1.0))

        now = time.monotonic()
        dt = 1.0 / 60.0 if self._last_update_t is None else min(now - self._last_update_t, 0.25)
        self._last_update_t = now

        # Punch: short-term loudness vs. its slow running average. Loud hits
        # push it above 1, quiet passages below.
        punch = self._raw_env / max(self._raw_env_slow, 1e-6)
        punch_c = float(np.clip(punch, 0.0, 2.0))

        # Audio-driven rotation: the phase knob sets the maximum rate; the
        # music's punch gates it, so figures spin up on loud passages and
        # settle when the music backs off. Up to 2x knob-degrees per second.
        rate_deg = float(phase_deg) * 2.0 * punch_c
        self._auto_phase = (self._auto_phase + math.radians(rate_deg) * dt) % (2.0 * math.pi)

        # Volume-driven deflection: beam breathes with loudness dynamics.
        amp_target = float(np.clip(punch, 0.35, 2.2))
        a_amp = 0.5 if amp_target > self._amp_mod else 0.02 + 0.08 * (1.0 - s)
        self._amp_mod += a_amp * (amp_target - self._amp_mod)

        if len(frames):
            self._push(self._mono, frames.mean(axis=1))
            beam = self._process(frames, self._auto_phase)
            self._push(self._out, beam)

            raw_rms = float(np.sqrt(np.mean(np.square(frames)) + 1e-12))
            band_rms = float(np.sqrt(np.mean(np.sum(np.square(beam), axis=1)) + 1e-12))
            rel = 0.004 + 0.06 * (1.0 - s)
            for name, val in (("_raw_env", raw_rms), ("_band_env", band_rms)):
                cur = getattr(self, name)
                a = 0.3 if val > cur else rel
                setattr(self, name, cur + a * (val - cur))
            # Slow loudness average; the punch ratio above is measured
            # against this. Rises and falls over several seconds.
            self._raw_env_slow += 0.012 * (raw_rms - self._raw_env_slow)
            self._raw_env_slow = max(self._raw_env_slow, 1e-6)

        pts, periods = self._beam_points()

        # Auto-gain: fast attack, Smooth-controlled release, so the figure
        # fills the screen whether the band is loud or a quiet partial.
        level = float(np.sqrt(np.mean(np.sum(np.square(pts), axis=1)) + 1e-12))
        release = 0.003 + 0.05 * (1.0 - s)
        self._agc_env += (0.25 if level > self._agc_env else release) * (level - self._agc_env)
        self.auto_gain = float(np.clip(0.42 / max(self._agc_env, 1e-6), 0.5, 400.0))
        # Below the noise floor the gain is clamped, so true silence collapses
        # to a dot instead of amplified hiss.
        pts = 0.98 * np.tanh(pts * (self.auto_gain / 0.98))

        ratio = self._band_env / max(self._raw_env, 1e-6)
        target_level = float(np.clip(1.6 * ratio, 0.0, 1.0))
        self._band_level += (0.3 - 0.27 * s) * (target_level - self._band_level)

        return AudioFeatures(
            points=pts.astype(np.float32),
            spectrum=tuple(float(v) for v in self._spectrum()),
            band_level=self._band_level,
            center_hz=self._fc,
            q=self._q,
            band_edges=self._edges,
            periods_shown=periods,
            auto_gain=self.auto_gain,
            amp_mod=self._amp_mod,
            phase_deg=math.degrees(self._auto_phase),
            synthetic=self._test_tone,
            capture_available=self._capture_available,
            capture_error=self._capture_error,
        )
