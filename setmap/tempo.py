"""Window-level tempo evidence and context-aware correction."""

from statistics import median

import librosa
import numpy as np

from setmap.schema import WindowFeatures

_MIN_CORRELATION = 0.20
_RELIABLE = 0.40


def measure_tempo(
    onset: np.ndarray, sr: int, hop_length: int, minimum: float, maximum: float,
) -> dict:
    """Measure pulse tempo and refine its period on the onset autocorrelation."""
    estimate = dict(raw_bpm=None, bpm=None, bpm_confidence=None, bpm_status="insufficient")
    if onset.size < 3 or not np.isfinite(onset).all() or np.ptp(onset) < 1e-6:
        return estimate
    tempo, beats = librosa.beat.beat_track(onset_envelope=onset, sr=sr, hop_length=hop_length)
    raw = float(np.asarray(tempo).reshape(-1)[0])
    if not np.isfinite(raw) or raw <= 0:
        return estimate
    estimate["raw_bpm"] = raw
    if beats.size < 4:
        estimate["bpm_confidence"] = 0.0
        return estimate

    centered = onset - onset.mean()
    correlation = librosa.autocorrelate(centered)
    peak_area = 1 + 2 * max(0.0, correlation[1] / correlation[0])
    frames_per_minute = 60 * sr / hop_length
    candidates = []
    for multiplier in (1, 2, 0.5):
        bpm = raw * multiplier
        if not minimum <= bpm <= maximum:
            continue
        period = round(frames_per_minute / bpm)
        if not 2 <= period < correlation.size - 2:
            continue
        period += int(np.argmax(correlation[period - 1:period + 2])) - 1
        left, peak, right = correlation[period - 1:period + 2] / correlation[0]
        curvature = 2 * peak - left - right
        shift = float(np.clip((right - left) / (2 * curvature), -0.5, 0.5)) if curvature > 0 else 0.0
        refined = frames_per_minute / (period + shift)
        cycles = onset.size / period
        # Fractional-frame periods split sharp peaks across adjacent lags.
        support = np.clip(sum(max(0.0, value) for value in (left, peak, right)) / peak_area, 0, 1)
        confidence = float(support * min(1, cycles / 8))
        # Prefer the faster pulse only when both rates have strong, comparable evidence.
        rank = confidence
        if multiplier != 1:
            rank -= 0.12
        if multiplier == 2 and confidence >= 0.8:
            rank = confidence + 0.04
        candidates.append((rank, confidence, refined if minimum <= refined <= maximum else bpm,
                           multiplier))

    if not candidates:
        estimate["bpm_status"] = "outside_range"
        return estimate
    _, confidence, bpm, multiplier = max(candidates, key=lambda candidate: candidate[0])
    estimate["bpm_confidence"] = confidence
    if confidence < _MIN_CORRELATION:
        estimate["bpm_status"] = "weak"
    else:
        estimate["bpm"] = bpm
        estimate["bpm_status"] = "measured" if multiplier == 1 else "alternate_pulse"
    return estimate


def _near(first: float, second: float) -> bool:
    return abs(first - second) <= max(2, 0.03 * second)


def _reliable(record: WindowFeatures) -> bool:
    return record.bpm is not None and (record.bpm_confidence or 0) >= _RELIABLE


def _context(
    records: list[WindowFeatures], index: int,
) -> tuple[WindowFeatures, WindowFeatures] | None:
    if len(records) < 3:
        return None
    if index == 0:
        return records[1], records[2]
    if index == len(records) - 1:
        return records[-3], records[-2]
    return records[index - 1], records[index + 1]


def stabilize_tempo(records: list[WindowFeatures]) -> None:
    """Suppress isolated conflicts while keeping stable changes and missing values."""
    corrections = []
    for index, record in enumerate(records):
        neighbors = _context(records, index)
        if record.bpm is None or neighbors is None or not all(map(_reliable, neighbors)):
            continue
        before, after = neighbors
        if not _near(before.bpm, after.bpm):
            continue
        reference = median([before.bpm, after.bpm])
        confidence = record.bpm_confidence or 0
        edge = index in (0, len(records) - 1)
        if _near(record.bpm, reference):
            if not edge and abs(record.bpm - reference) >= 1.5 and confidence < _RELIABLE:
                corrections.append((record, (record.bpm + reference) / 2,
                                    confidence, "smoothed"))
            continue
        duration = record.end_s - record.start_s
        neighbor_duration = min(other.end_s - other.start_s for other in neighbors)
        truncated = duration < 0.85 * neighbor_duration
        if edge and not truncated and confidence >= _RELIABLE:
            # A full-strength terminal observation may be the start of a real change.
            continue
        if any(_near(record.bpm * factor, reference) for factor in (0.5, 2)):
            corrected = min((record.bpm / 2, record.bpm * 2), key=lambda bpm: abs(bpm - reference))
            corrections.append((record, corrected, min(confidence, _RELIABLE), "context_pulse"))
        elif abs(record.bpm - reference) > 0.1 * reference or confidence < 0.7 or truncated:
            # Neighbor agreement identifies a conflict, but cannot measure the local tempo.
            corrections.append((record, None, confidence, "isolated_conflict"))

    for record, bpm, confidence, status in corrections:
        record.bpm = bpm
        record.bpm_confidence = confidence
        record.bpm_status = status
