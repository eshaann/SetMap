import numpy as np
import pytest

from setmap.features import CAMELOT_MAP
from setmap.key_analysis import measure_key, stabilize_keys
from setmap.schema import WindowFeatures


@pytest.mark.parametrize(("notes", "expected", "code"), [
    ([60, 64, 67], "C major", "8B"),
    ([57, 60, 64], "A minor", "8A"),
    ([60, 63, 67], "C minor", "5A"),
])
def test_estimates_tonal_triads_with_detuning_and_percussion(notes, expected, code):
    rate = 22050
    t = np.arange(rate * 10) / rate
    pitches = [440 * 2 ** ((note + 0.22 - 69) / 12) for note in notes]
    signal = sum(0.15 * np.sin(2 * np.pi * frequency * t) for frequency in pitches)
    signal[::rate // 2] += 0.5
    estimate = measure_key(signal, rate)
    assert (estimate["key"], estimate["camelot"]) == (expected, code)
    assert (estimate["raw_key"], estimate["raw_camelot"]) == (expected, code)
    assert 0 < estimate["key_confidence"] <= 1


def test_silence_noise_and_percussive_clicks_have_no_key_candidate():
    rate = 22050
    silence = np.zeros(rate * 10)
    clicks = silence.copy()
    clicks[::rate // 2] = 0.8
    noise = np.random.default_rng(811).normal(0, 0.2, silence.size)
    for signal in (silence, clicks, noise):
        estimate = measure_key(signal, rate)
        assert estimate["key"] is estimate["raw_key"] is None
        assert estimate["key_status"] == "insufficient_harmony"


def _window(index, raw_key="C major", confidence=0.65, *, accepted=True):
    start = index * 15
    code = CAMELOT_MAP.get(raw_key)
    return WindowFeatures(
        start, start + 60, start + 30,
        raw_key=raw_key, raw_camelot=code,
        key=raw_key if accepted else None,
        camelot=code if accepted else None,
        key_confidence=confidence,
    )


def test_resolves_only_one_supported_ambiguous_window():
    records = [
        _window(0), _window(1, confidence=0.12, accepted=False), _window(2),
        _window(3, raw_key=None, confidence=None, accepted=False), _window(4),
        _window(5, confidence=0.12, accepted=False),
        _window(6, confidence=0.12, accepted=False), _window(7),
    ]
    stabilize_keys(records)
    assert records[1].key == "C major"
    assert records[1].key_status == "neighbor_supported"
    assert all(records[index].key is None for index in (3, 5, 6))
    assert records[3].raw_key is None


def test_keeps_sustained_key_change_and_marks_isolated_low_confidence_change():
    records = [
        _window(0), _window(1, "A minor", 0.25), _window(2),
        _window(3, "G major"), _window(4, "G major"),
    ]
    stabilize_keys(records)
    assert [record.key for record in records] == ["C major", None, "C major", "G major", "G major"]
    assert records[1].raw_key == "A minor"
    assert records[1].raw_camelot == "8A"
