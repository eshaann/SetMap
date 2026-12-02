import io

import numpy as np
import pytest
import soundfile as sf

from setmap.structural_features import extract_structural_features


def _wav(samples: np.ndarray, rate: int) -> bytes:
    output = io.BytesIO()
    sf.write(output, samples, rate, format="WAV", subtype="FLOAT")
    return output.getvalue()


@pytest.mark.parametrize(("duration", "centers"), [
    (0, []),
    (0.01, [0.005]),
    (2, [1]),
    (4, [1, 2, 3]),
    (4.3, [1, 2, 3, 3.65]),
])
def test_windows_align_to_decoded_duration_including_short_tail(duration, centers):
    rate = 8000
    features = extract_structural_features(_wav(np.zeros(round(duration * rate)), rate))
    assert features.duration_s == pytest.approx(duration)
    assert features.times == pytest.approx(centers)
    assert features.window_s == 2
    assert features.hop_s == 1
    assert features.timbre.shape[0] == len(centers)
    for values in (features.rms, features.low_rms, features.onset, features.timbre):
        assert np.isfinite(values).all()
        assert not values.any()


def test_low_band_rms_and_gain_invariant_timbre():
    rate = 22050
    times = np.arange(5 * rate) / rate
    bass = 0.25 * np.sin(2 * np.pi * 100 * times)
    treble = 0.15 * np.sin(2 * np.pi * 2700 * times)
    features = extract_structural_features(_wav(bass + treble, rate))
    quiet = extract_structural_features(_wav((bass + treble) * 0.01, rate))
    assert features.rms == pytest.approx(np.full(4, np.hypot(0.25, 0.15) / np.sqrt(2)), abs=1e-5)
    assert features.low_rms == pytest.approx(np.full(4, 0.25 / np.sqrt(2)), abs=5e-4)
    assert features.timbre.sum(axis=1) == pytest.approx(np.ones(4))
    assert quiet.timbre == pytest.approx(features.timbre, abs=1e-6)
    assert quiet.rms == pytest.approx(features.rms * 0.01, rel=2e-5)


def test_positive_flux_detects_repeated_attacks_and_band_change():
    rate = 16000
    times = np.arange(20 * rate) / rate
    sustained = 0.3 * np.sin(2 * np.pi * 100 * times)
    attacks = 0.3 * np.sin(2 * np.pi * 1800 * times) * np.exp(-20 * (times % 0.5))
    features = extract_structural_features(_wav(np.where(times < 10, sustained, attacks), rate))
    before = features.times < 9
    after = features.times > 11
    assert features.onset[after].mean() > 10 * features.onset[before].mean()
    assert features.low_rms[before].min() > 10 * features.low_rms[after].max()
    assert np.argmax(features.timbre[before].mean(axis=0)) != np.argmax(features.timbre[after].mean(axis=0))


def test_nonfinite_playback_audio_has_explicit_error():
    with pytest.raises(ValueError, match="non-finite"):
        extract_structural_features(_wav(np.array([0, np.nan]), 8000))


def test_configured_resolution_preserves_alignment_and_reports_actual_sample_hop():
    rate = 8000
    playback = _wav(np.zeros(5 * rate), rate)
    features = extract_structural_features(playback, window_s=3.0, hop_s=1.50001)
    assert features.window_s == 3.0
    assert features.hop_s == 1.5
    assert features.times == pytest.approx([1.5, 3, 4])


@pytest.mark.parametrize(("window", "hop"), [(2, 0), (2, 3), (float("inf"), 1), (2, 1e-9)])
def test_invalid_resolution_has_explicit_error(window, hop):
    with pytest.raises(ValueError, match="Structure"):
        extract_structural_features(_wav(np.zeros(8000), 8000), window_s=window, hop_s=hop)
