"""Window-level tempo, chroma and loudness features."""

import librosa
import numpy as np

_CHROMATIC_NAMES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
_MAJOR_CAMELOT = (8, 3, 10, 5, 12, 7, 2, 9, 4, 11, 6, 1)
_MINOR_CAMELOT = (5, 12, 7, 2, 9, 4, 11, 6, 1, 8, 3, 10)
CAMELOT_MAP = {
    f"{note} {mode}": f"{code}{suffix}"
    for note_index, note in enumerate(_CHROMATIC_NAMES)
    for mode, suffix, code in (
        ("major", "B", _MAJOR_CAMELOT[note_index]),
        ("minor", "A", _MINOR_CAMELOT[note_index]),
    )
}

_MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
_PROFILE_KEYS = [
    f"{note} {mode}" for mode in ("major", "minor") for note in _CHROMATIC_NAMES
]


def _key_profiles() -> np.ndarray:
    profiles = []
    for profile in (_MAJOR_PROFILE, _MINOR_PROFILE):
        centered = profile - profile.mean()
        unit = centered / np.linalg.norm(centered)
        profiles.extend(np.roll(unit, offset) for offset in range(12))
    return np.array(profiles)


_PROFILES = _key_profiles()
_HOP_LENGTH = 512


def _estimate_key(y: np.ndarray, sr: int) -> tuple[str | None, float]:
    chroma = librosa.feature.chroma_stft(y=y, sr=sr, hop_length=_HOP_LENGTH)
    average = np.mean(chroma, axis=1)
    centered = average - average.mean()
    magnitude = np.linalg.norm(centered)
    if magnitude < 0.15 or np.count_nonzero(average >= 0.35 * average.max()) < 3:
        return None, 0.0
    correlations = _PROFILES @ (centered / magnitude)
    previous, best = np.argsort(correlations)[-2:]
    margin = correlations[best] - correlations[previous]
    confidence = float(np.clip(margin / 0.2, 0, 1))
    if correlations[best] < 0.55 or confidence < 0.20:
        return None, confidence
    return _PROFILE_KEYS[best], confidence


def _estimate_tempo(
    onset: np.ndarray, sr: int, minimum: float, maximum: float,
) -> tuple[float | None, float]:
    if not np.any(onset > 0):
        return None, 0.0
    tempo, beats = librosa.beat.beat_track(onset_envelope=onset, sr=sr, hop_length=_HOP_LENGTH)
    bpm = float(np.asarray(tempo).reshape(-1)[0])
    if not np.isfinite(bpm) or bpm <= 0 or beats.size < 4:
        return None, 0.0

    centered = onset - onset.mean()
    correlations = librosa.autocorrelate(centered)
    if correlations[0] <= 0:
        return None, 0.0
    expected = float(np.clip(60 * sr / (_HOP_LENGTH * bpm), 1, onset.size - 1))
    period = int(round(expected))
    confidence = float(np.clip(correlations[period] / correlations[0], 0, 1))
    if confidence < 0.20:
        return None, confidence

    candidates = (bpm, 2 * bpm, bpm / 2)
    in_range = next((value for value in candidates if minimum <= value <= maximum), None)
    return in_range, confidence if in_range is not None else 0.0


def extract_dsp_features(
    y: np.ndarray, sr: int, start_s: float, end_s: float, *,
    tempo_min_bpm: float = 70.0, tempo_max_bpm: float = 200.0,
) -> dict:
    """Measure a window without normalizing relative energy across the file."""
    raw_rms = float(np.sqrt(np.mean(np.square(y, dtype=np.float64)))) if y.size else 0.0
    features = {
        "bpm": None,
        "bpm_confidence": None,
        "key": None,
        "camelot": None,
        "key_confidence": None,
        "raw_rms": raw_rms,
        "onset_strength": 0.0,
    }
    if raw_rms < 1e-5 or y.size < 2048:
        return features

    onset = librosa.onset.onset_strength(y=y, sr=sr, hop_length=_HOP_LENGTH)
    bpm, bpm_confidence = _estimate_tempo(onset, sr, tempo_min_bpm, tempo_max_bpm)
    key, key_confidence = _estimate_key(y, sr)
    features.update(
        bpm=bpm,
        bpm_confidence=bpm_confidence,
        key=key,
        camelot=CAMELOT_MAP.get(key),
        key_confidence=key_confidence,
        onset_strength=float(np.mean(np.maximum(onset, 0))),
    )
    return features
