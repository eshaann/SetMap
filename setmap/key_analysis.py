"""Estimate tonal key from prominent spectral peaks and nearby observations."""

import numpy as np
from scipy.fft import rfft

from setmap.features import CAMELOT_MAP, _PROFILE_KEYS, _PROFILES
from setmap.schema import WindowFeatures

_MIN_HARMONIC_FRACTION = 0.20
_MIN_TONAL_FIT = 0.50
_KEY_THRESHOLD = 0.20
_NEIGHBOR_THRESHOLD = 0.35


def _tonal_chroma(samples: np.ndarray, sr: int) -> np.ndarray | None:
    frame_size = min(8192, 2 ** (max(1, int(sr * 0.35)) - 1).bit_length())
    if samples.size < frame_size:
        return None
    hop = max(frame_size // 2, round(sr * 0.20))
    frames = np.lib.stride_tricks.sliding_window_view(samples, frame_size)[::hop]
    window = np.hanning(frame_size).astype(np.float32)
    spectra = np.abs(rfft(frames * window, axis=1))
    first = max(1, int(np.ceil(55 * frame_size / sr)))
    last = min(spectra.shape[1] - 1, int(3500 * frame_size / sr) + 1)
    if last - first < 3:
        return None

    band = spectra[:, first:last]
    power = band ** 2
    mean_power = power.mean(axis=1)
    flatness = np.exp(np.log(np.maximum(power, 1e-12)).mean(axis=1)) / np.maximum(mean_power, 1e-12)
    tonal_frames = (flatness < 0.15) & (mean_power > max(1e-8, float(mean_power.max()) * 0.002))
    if np.mean(tonal_frames) < _MIN_HARMONIC_FRACTION:
        return None

    left = spectra[:, first - 1:last - 1]
    right = spectra[:, first + 1:last + 1]
    peak_mask = (band > left) & (band >= right) & (band >= 0.05 * band.max(axis=1, keepdims=True))
    row, column = np.nonzero(peak_mask & tonal_frames[:, None])
    if row.size == 0:
        return None

    # Refine peak frequencies before mapping to pitch class, especially for bass notes.
    a, b, c = (np.log(np.maximum(side[row, column], 1e-8)) for side in (left, band, right))
    offset = np.clip(0.5 * (a - c) / np.minimum(a - 2 * b + c, -1e-8), -0.5, 0.5)
    pitch = 69 + 12 * np.log2((column + first + offset) * sr / (440 * frame_size))
    # Estimate peak amplitude at the interpolated vertex to reduce FFT-bin scalloping.
    peak_amplitude = np.exp(b - 0.25 * (a - c) * offset)
    frame_peak = np.zeros(tonal_frames.size, dtype=peak_amplitude.dtype)
    np.maximum.at(frame_peak, row, peak_amplitude)
    peak_weight = peak_amplitude / frame_peak[row]
    tuning_vector = np.sum(peak_weight * np.exp(2j * np.pi * pitch))
    tuning = np.angle(tuning_vector) / (2 * np.pi) if abs(tuning_vector) > 0.35 * peak_weight.sum() else 0.0
    tuned_pitch = pitch - tuning
    rounded = np.rint(tuned_pitch).astype(int)
    close = np.abs(tuned_pitch - rounded) <= 0.35

    chroma = np.zeros((tonal_frames.size, 12))
    np.maximum.at(chroma, (row[close], rounded[close] % 12), peak_weight[close])
    pitch_strength = chroma.mean(axis=0)
    if pitch_strength.max() == 0 or np.count_nonzero(pitch_strength >= 0.18 * pitch_strength.max()) < 3:
        return None
    return pitch_strength


def measure_key(samples: np.ndarray, sr: int) -> dict:
    """Return a raw tonal candidate and a confidence-filtered key when supported."""
    result = dict(raw_key=None, raw_camelot=None, key=None, camelot=None,
                  key_confidence=None, key_status="insufficient_harmony")
    chroma = _tonal_chroma(np.asarray(samples, dtype=np.float32), sr)
    if chroma is None:
        return result
    centered = chroma - chroma.mean()
    magnitude = np.linalg.norm(centered)
    if magnitude <= 1e-8:
        return result
    correlations = _PROFILES @ (centered / magnitude)
    previous, best = np.argsort(correlations)[-2:]
    if correlations[best] < _MIN_TONAL_FIT:
        return result

    confidence = float(np.clip((correlations[best] - correlations[previous]) / 0.20, 0, 1))
    raw = _PROFILE_KEYS[best]
    result.update(raw_key=raw, raw_camelot=CAMELOT_MAP[raw], key_confidence=confidence,
                  key_status="ambiguous")
    if confidence >= _KEY_THRESHOLD:
        result.update(key=raw, camelot=CAMELOT_MAP[raw], key_status="measured")
    return result


def stabilize_keys(records: list[WindowFeatures]) -> None:
    """Use two neighboring confident keys to resolve supported isolated ambiguity."""
    estimates = [(record.key, record.key_confidence or 0.0) for record in records]
    for index in range(1, len(records) - 1):
        previous, current, following = records[index - 1:index + 2]
        left, middle, right = estimates[index - 1:index + 2]
        if (
            left[0] is None or left[0] != right[0]
            or min(left[1], right[1]) < _NEIGHBOR_THRESHOLD
            or previous.end_s < current.start_s or current.end_s < following.start_s
        ):
            continue
        if middle[0] is None and current.raw_key == left[0] and middle[1] >= 0.08:
            current.key = left[0]
            current.camelot = CAMELOT_MAP[left[0]]
            current.key_status = "neighbor_supported"
        elif middle[0] is not None and middle[0] != left[0] and middle[1] < _NEIGHBOR_THRESHOLD:
            current.key = current.camelot = None
            current.key_status = "isolated_uncertain"
