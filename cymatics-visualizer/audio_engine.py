"""Real-time loopback capture and audio feature extraction.

On Windows, soundcard's WASAPI loopback captures system output (for example
Spotify playback) without requiring a microphone or virtual audio cable.  If a
loopback device cannot be opened, the engine automatically falls back to a
synthetic test signal; the T key toggles that signal manually.
"""

from __future__ import annotations

import threading
import time
import warnings
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.signal import find_peaks

try:  # soundcard is platform-dependent enough that import failure is possible.
    import soundcard as sc
except Exception:  # pragma: no cover - depends on host audio stack
    sc = None


SPECTRUM_BINS = 24


@dataclass
class AudioFeatures:
    """Feature bundle consumed by the renderer."""

    sub: float = 0.0
    mid: float = 0.0
    high: float = 0.0
    peaks_hz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    spectrum: tuple[float, ...] = ()
    auto_gain: float = 1.0
    synthetic: bool = False
    capture_available: bool = False
    capture_error: str = ""


class AudioEngine:
    """Threaded stereo loopback capture plus real-time FFT feature extraction."""

    def __init__(
        self,
        sample_rate: int = 48_000,
        fft_size: int = 4096,
        block_size: int = 2048,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.fft_size = int(fft_size)
        self.block_size = int(block_size)

        self._ring = np.zeros(self.fft_size, dtype=np.float32)
        self._write_pos = 0
        self._samples_written = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._capture_available = False
        self._capture_error = "capture thread not started"

        self._test_tone = False
        self._auto_test_tone = False
        self._silence_started_at: Optional[float] = None
        self._synth_start = time.monotonic()
        self._band_state = np.zeros(3, dtype=np.float32)
        self._peak_state = np.zeros(3, dtype=np.float32)
        self._spectrum_state = np.zeros(SPECTRUM_BINS, dtype=np.float32)
        self._level_state = 0.3
        self.auto_gain = 1.0
        self.smoothing = 0.3
        self._window = np.hanning(self.fft_size).astype(np.float32)
        self._freqs = np.fft.rfftfreq(self.fft_size, 1.0 / self.sample_rate)
        edges = np.geomspace(30.0, 14000.0, SPECTRUM_BINS + 1)
        self._spec_masks = [
            (self._freqs >= lo) & (self._freqs < hi)
            for lo, hi in zip(edges[:-1], edges[1:])
        ]
        # Gentle high-frequency tilt so quiet treble bins still register.
        self._spec_tilt = np.linspace(1.0, 1.7, SPECTRUM_BINS).astype(np.float32)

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
        return self._test_tone

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._capture_loop,
            name="loopback-capture",
            daemon=True,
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

        # Newer soundcard versions expose WASAPI loopback directly on Speaker.
        if hasattr(speaker, "recorder"):
            try:
                return speaker.recorder(samplerate=self.sample_rate, channels=2)
            except TypeError:
                return speaker.recorder(samplerate=self.sample_rate)
            except Exception:
                # Fall through to the explicit loopback microphone form below.
                pass

        # Older examples expose loopback as a microphone backed by the speaker.
        loopback = sc.get_microphone(id=str(speaker.name), include_loopback=True)
        try:
            return loopback.recorder(samplerate=self.sample_rate, channels=2)
        except TypeError:
            return loopback.recorder(samplerate=self.sample_rate)

    def _capture_loop(self) -> None:
        # Occasional WASAPI discontinuities are unavoidable under load and are
        # handled gracefully (the ring buffer just gets a tiny gap); silence
        # the per-block warning so it doesn't spam the console.
        warnings.filterwarnings("ignore", message="data discontinuity in recording")
        try:
            recorder_cm = self._open_loopback_recorder()
            with recorder_cm as recorder:
                self._capture_available = True
                self._capture_error = ""
                while not self._stop.is_set():
                    frames = np.asarray(recorder.record(numframes=self.block_size))
                    self._append_capture(frames)
        except Exception as exc:  # pragma: no cover - host-audio dependent
            self._capture_available = False
            self._capture_error = str(exc)
            # A prototype should still be demonstrable when Spotify/loopback is
            # unavailable, so synthetic mode switches itself on as a fallback.
            self._test_tone = True

    def _append_capture(self, frames: np.ndarray) -> None:
        if frames.size == 0:
            return
        if frames.ndim == 2:
            mono = frames.mean(axis=1)
        else:
            mono = frames
        mono = np.asarray(mono, dtype=np.float32)
        count = len(mono)

        with self._lock:
            if count >= self.fft_size:
                self._ring[:] = mono[-self.fft_size :]
                self._write_pos = 0
                self._samples_written += self.fft_size
                return

            end = (self._write_pos + count) % self.fft_size
            if end > self._write_pos or count == self.fft_size:
                self._ring[self._write_pos : self._write_pos + count] = mono
            else:
                first = self.fft_size - self._write_pos
                self._ring[self._write_pos :] = mono[:first]
                self._ring[:end] = mono[first:]
            self._write_pos = end
            self._samples_written += count

    def _latest_samples(self) -> np.ndarray:
        with self._lock:
            ring = self._ring.copy()
            write_pos = self._write_pos
            samples_written = self._samples_written

        if samples_written == 0:
            return np.zeros(self.fft_size, dtype=np.float32)
        indices = (write_pos + np.arange(self.fft_size)) % self.fft_size
        out = ring[indices]
        if samples_written < self.fft_size:
            out[: self.fft_size - samples_written] = 0.0
        return out

    def _synthetic_samples(self) -> np.ndarray:
        """Musical test signal with moving bass, midrange, and harmonic content."""
        duration = self.fft_size / self.sample_rate
        end_t = time.monotonic() - self._synth_start
        t = end_t - duration + np.arange(self.fft_size) / self.sample_rate

        slow = 0.5 + 0.5 * np.sin(2.0 * np.pi * 0.09 * end_t)
        bass_freq = 52.0 + 42.0 * slow
        mid_freq = 260.0 + 160.0 * (0.5 + 0.5 * np.sin(2.0 * np.pi * 0.13 * end_t))
        high_freq = 2400.0 + 1600.0 * (0.5 + 0.5 * np.sin(2.0 * np.pi * 0.07 * end_t))

        signal = (
            0.55 * np.sin(2.0 * np.pi * bass_freq * t)
            + 0.24 * np.sin(2.0 * np.pi * mid_freq * t)
            + 0.12 * np.sin(2.0 * np.pi * high_freq * t)
            + 0.08 * np.sin(2.0 * np.pi * 3.0 * mid_freq * t)
        )
        pulse = 0.65 + 0.35 * np.sin(2.0 * np.pi * 1.7 * t)
        return (signal * pulse).astype(np.float32)

    def _band_rms(self, spectrum: np.ndarray) -> np.ndarray:
        """Compute time-domain RMS for three frequency bands from masked FFTs."""
        edges = ((20.0, 150.0), (150.0, 2000.0), (2000.0, 12000.0))
        values = []
        for lo, hi in edges:
            mask = (self._freqs >= lo) & (self._freqs <= hi)
            band_spec = np.zeros_like(spectrum)
            band_spec[mask] = spectrum[mask]
            band_time = np.fft.irfft(band_spec, n=self.fft_size)
            values.append(float(np.sqrt(np.mean(np.square(band_time)) + 1e-12)))
        return np.asarray(values, dtype=np.float32)

    def _smooth_bands(self, raw: np.ndarray) -> np.ndarray:
        # Fixed perceptual gains plus soft compression keep normal desktop
        # output in range without making every new peak clamp to exactly 1.0.
        gains = np.asarray((5.0, 8.0, 14.0), dtype=np.float32)
        normalized = 1.0 - np.exp(-raw * gains)
        s = float(np.clip(self.smoothing, 0.0, 1.0))
        attack_alpha = 0.5 - 0.44 * s
        release_alpha = 0.14 - 0.125 * s
        attack = normalized > self._band_state
        alpha = np.where(attack, attack_alpha, release_alpha).astype(np.float32)
        self._band_state += alpha * (normalized - self._band_state)
        return np.clip(self._band_state, 0.0, 1.0)

    def _spectrum(self, magnitude: np.ndarray) -> np.ndarray:
        """Log-spaced spectrum levels for the EQ meter, smoothed like the bands."""
        raw = np.asarray(
            [
                float(magnitude[m].mean()) if m.any() else 0.0
                for m in self._spec_masks
            ],
            dtype=np.float32,
        )
        normalized = 1.0 - np.exp(-raw * 14.0 * self._spec_tilt)
        s = float(np.clip(self.smoothing, 0.0, 1.0))
        attack = normalized > self._spectrum_state
        alpha = np.where(attack, 0.5 - 0.44 * s, 0.14 - 0.125 * s).astype(np.float32)
        self._spectrum_state += alpha * (normalized - self._spectrum_state)
        return np.clip(self._spectrum_state, 0.0, 1.0)

    def _dominant_peaks(self, magnitude: np.ndarray) -> tuple[float, float, float]:
        valid = (self._freqs >= 20.0) & (self._freqs <= 12000.0)
        valid_indices = np.flatnonzero(valid)
        if len(valid_indices) == 0:
            return (0.0, 0.0, 0.0)

        band_mag = magnitude[valid_indices]
        max_mag = float(np.max(band_mag)) if len(band_mag) else 0.0
        if max_mag < 1e-5:
            return (0.0, 0.0, 0.0)

        indices, _ = find_peaks(
            band_mag,
            prominence=max_mag * 0.06,
            distance=max(2, int(25.0 / (self.sample_rate / self.fft_size))),
        )
        if len(indices) == 0:
            strongest = valid_indices[int(np.argmax(band_mag))]
            return (float(self._freqs[strongest]), 0.0, 0.0)

        order = np.argsort(band_mag[indices])[::-1][:3]
        selected = sorted(float(self._freqs[valid_indices[indices[i]]]) for i in order)
        selected += [0.0] * (3 - len(selected))
        return tuple(selected[:3])  # type: ignore[return-value]

    def _update_automatic_fallback(self, captured: np.ndarray) -> None:
        """Use the test tone after sustained loopback silence, then recover automatically."""
        captured_rms = float(np.sqrt(np.mean(np.square(captured)) + 1e-12))
        now = time.monotonic()

        if self._auto_test_tone:
            if captured_rms > 2.0e-4:
                self._test_tone = False
                self._auto_test_tone = False
                self._silence_started_at = None
            return

        if self._test_tone or not self._capture_available:
            return

        if captured_rms > 2.0e-5:
            self._silence_started_at = None
            return

        if self._silence_started_at is None:
            self._silence_started_at = now
        elif now - self._silence_started_at > 30.0:
            self._test_tone = True
            self._auto_test_tone = True
            self._silence_started_at = None

    def update(self) -> AudioFeatures:
        """Return current smoothed bands and dominant FFT peaks."""
        captured = self._latest_samples()
        self._update_automatic_fallback(captured)
        if self._test_tone:
            samples = self._synthetic_samples()
        else:
            samples = captured

        centered = samples - float(np.mean(samples))

        # Auto-gain control: loopback sits ~10-20 dB below the synthetic test
        # tone, which starves every downstream feature. Track the RMS level
        # slowly (fast attack, very slow release so transients stay dynamic)
        # and normalize toward a target level before the FFT.
        level = float(np.sqrt(np.mean(np.square(centered)) + 1e-12))
        alpha = 0.05 if level > self._level_state else 0.004
        self._level_state += alpha * (level - self._level_state)
        self.auto_gain = float(
            np.clip(0.32 / max(self._level_state, 1e-4), 0.5, 25.0)
        )
        centered = centered * self.auto_gain
        complex_spec = np.fft.rfft(centered * self._window)
        magnitude = np.abs(complex_spec) / max(1.0, float(np.sum(self._window)) * 0.5)

        bands = self._smooth_bands(self._band_rms(complex_spec))
        peaks = self._dominant_peaks(magnitude)

        # Peak frequencies get the same treatment as the bands so the shader's
        # mode numbers morph continuously instead of jumping between frames.
        s = float(np.clip(self.smoothing, 0.0, 1.0))
        peak_alpha = 0.4 - 0.35 * s
        target = np.asarray(peaks, dtype=np.float32)
        self._peak_state += peak_alpha * (target - self._peak_state)

        return AudioFeatures(
            sub=float(bands[0]),
            mid=float(bands[1]),
            high=float(bands[2]),
            peaks_hz=tuple(float(p) for p in self._peak_state),
            spectrum=tuple(float(v) for v in self._spectrum(magnitude)),
            auto_gain=self.auto_gain,
            synthetic=self._test_tone,
            capture_available=self._capture_available,
            capture_error=self._capture_error,
        )
