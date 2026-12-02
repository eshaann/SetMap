"""Measure short-time audio dynamics and spectral shape from playback PCM."""

import io
from math import isfinite

import numpy as np
from scipy.fft import rfft, rfftfreq
import soundfile as sf

from setmap.event_schema import StructuralFeatures

WINDOW_S = 2.0
HOP_S = 1.0
FFT_TARGET_S = 0.08
LOW_FREQUENCY_HZ = 160
_BAND_EDGES_HZ = np.array([0, 40, 80, LOW_FREQUENCY_HZ, 320, 640, 1280, 2560, 5120, 10240, np.inf])
_LOW_BAND_COUNT = int(np.searchsorted(_BAND_EDGES_HZ, LOW_FREQUENCY_HZ))
_BATCH_FRAMES = 128


def _spectral_frames(samples: np.ndarray, rate: int) -> tuple[np.ndarray, np.ndarray]:
    """Return frame centers in sample units and Hann-corrected band powers."""
    fft_size = 1 << (max(32, round(rate * FFT_TARGET_S)) - 1).bit_length()
    fft_hop = fft_size // 4
    size = len(samples)
    if size < fft_size:
        before = (fft_size - size) // 2
        samples = np.pad(samples, (before, fft_size - size - before))

    frames = np.lib.stride_tricks.sliding_window_view(samples, fft_size)[::fft_hop]
    centers = np.arange(len(frames), dtype=np.float64) * fft_hop + min(size, fft_size) / 2
    window = np.hanning(fft_size).astype(np.float32)
    factor = np.full(fft_size // 2 + 1, 2 / (fft_size * np.dot(window, window)), dtype=np.float32)
    factor[[0, -1]] *= 0.5  # DC and Nyquist do not have mirrored bins.

    cuts = np.searchsorted(rfftfreq(fft_size, 1 / rate), _BAND_EDGES_HZ)
    occupied = np.diff(cuts) > 0
    bands = np.zeros((len(frames), len(occupied)), dtype=np.float32)
    for start in range(0, len(frames), _BATCH_FRAMES):
        stop = start + _BATCH_FRAMES
        spectrum = np.abs(rfft(frames[start:stop] * window, axis=1))
        spectrum **= 2
        spectrum *= factor
        bands[start:stop, occupied] = np.add.reduceat(spectrum, cuts[:-1][occupied], axis=1)

    return centers, bands


def _window_means(values: np.ndarray, left: np.ndarray, right: np.ndarray) -> np.ndarray:
    prefix = np.concatenate((np.zeros_like(values[:1]), values.cumsum(axis=0, dtype=np.float64)))
    counts = np.maximum(1, right - left)
    return (prefix[right] - prefix[left]) / (counts[:, None] if values.ndim == 2 else counts)


def extract_structural_features(
    playback_wav: bytes, *, window_s: float = WINDOW_S, hop_s: float = HOP_S
) -> StructuralFeatures:
    """Measure centered windows over decoded PCM using the selected resolution.

    RMS uses the time-domain signal. Low RMS uses band energy below 160 Hz.
    Onset intensity averages the Euclidean length of positive spectral changes
    between consecutive band-amplitude frames. Timbre is the per-window band
    power distribution normalized to unit sum and is zero for silence.
    """
    if not isfinite(window_s) or not isfinite(hop_s) or not 0 < hop_s <= window_s:
        raise ValueError("Structure resolution requires 0 < hop seconds <= window seconds.")
    audio, rate = sf.read(io.BytesIO(playback_wav), dtype="float32", always_2d=True)
    length = round(window_s * rate)
    hop = round(hop_s * rate)
    if hop == 0:
        raise ValueError("Structure hop is shorter than the audio sample resolution.")
    window_s, hop_s = length / rate, hop / rate
    samples = audio[:, 0] if audio.shape[1] == 1 else audio.mean(axis=1)
    if not np.isfinite(samples).all():
        raise ValueError("Playback audio contains non-finite samples.")
    size = len(samples)
    duration = size / rate
    if size == 0:
        empty = np.empty(0)
        timbre = np.empty((0, len(_BAND_EDGES_HZ) - 1))
        return StructuralFeatures(empty, empty, empty, empty, timbre, duration, window_s, hop_s)

    extra_hops = (max(0, size - length) + hop - 1) // hop
    starts = np.arange(extra_hops + 1) * hop
    ends = np.minimum(starts + length, size)
    times = (starts + ends) / (2 * rate)
    rms = np.empty(len(starts))
    for index, (start, end) in enumerate(zip(starts, ends, strict=True)):
        segment = samples[start:end]
        rms[index] = np.sqrt(np.dot(segment, segment) / len(segment))

    frame_centers, frame_powers = _spectral_frames(samples, rate)
    left = np.searchsorted(frame_centers, starts)
    right = np.searchsorted(frame_centers, ends)
    band_powers = _window_means(frame_powers, left, right)
    low_rms = np.sqrt(band_powers[:, :_LOW_BAND_COUNT].sum(axis=1))
    timbre = np.zeros_like(band_powers)
    total_power = band_powers.sum(axis=1, keepdims=True)
    np.divide(band_powers, total_power, out=timbre, where=total_power > 0)

    amplitudes = np.sqrt(frame_powers)
    increases = np.maximum(np.diff(amplitudes, axis=0), 0)
    flux = np.concatenate(([0.0], np.linalg.norm(increases, axis=1)))
    onset = _window_means(flux, left, right)
    return StructuralFeatures(times, rms, low_rms, onset, timbre, duration, window_s, hop_s)
