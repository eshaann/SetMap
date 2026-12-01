import librosa
import numpy as np

from setmap.features import CAMELOT_MAP, extract_dsp_features


def test_camelot_mapping():
    assert len(CAMELOT_MAP) == 24
    assert set(CAMELOT_MAP.values()) == {f"{number}{mode}" for number in range(1, 13) for mode in "AB"}
    for key, code in [
        ("C major", "8B"), ("A minor", "8A"), ("G major", "9B"),
        ("E minor", "9A"), ("F major", "7B"), ("D minor", "7A"), ("C minor", "5A"),
    ]:
        assert CAMELOT_MAP[key] == code


def test_silence_has_no_tempo_or_key():
    features = extract_dsp_features(np.zeros(22050 * 10), 22050, 0, 10)
    assert features["bpm"] is None
    assert features["key"] is None
    assert features["camelot"] is None
    assert features["raw_rms"] == features["onset_strength"] == 0


def test_click_track_tempo():
    rate = 22050
    y = librosa.clicks(times=np.arange(0, 20, 60 / 128), sr=rate, length=20 * rate)
    features = extract_dsp_features(y, rate, 0, 20)
    assert features["bpm"] is not None
    assert abs(features["bpm"] - 128) < 5
    assert 0 < features["bpm_confidence"] <= 1


def test_simple_chords_have_no_impossible_mapping():
    rate = 22050
    t = np.arange(10 * rate) / rate
    for frequencies, valid_keys in [
        ((261.63, 329.63, 392), ("C major",)),
        ((220, 261.63, 329.63), ("A minor",)),
    ]:
        y = sum(np.sin(2 * np.pi * frequency * t) for frequency in frequencies) / 3
        features = extract_dsp_features(y, rate, 0, 10)
        assert features["key"] in (*valid_keys, None)
        assert features["camelot"] == CAMELOT_MAP.get(features["key"])
