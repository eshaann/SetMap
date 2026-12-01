import wave

import numpy as np
import pytest

from setmap.audio import DecodeError, InvalidAudioError, decode_audio, make_windows, probe_duration
from setmap.schema import WindowConfig


def test_window_boundaries_and_tail():
    config = WindowConfig()
    audio = np.zeros(1210, dtype=np.float32)
    assert [(start, end) for start, end, _ in make_windows(audio[:1200], 10, config)] == [
        (0, 30), (15, 45), (30, 60), (45, 75), (60, 90), (75, 105), (90, 120)
    ]
    tail = make_windows(audio, 10, config)[-1]
    assert tail[:2] == (105, 121)
    assert tail[2].size == 160


def test_short_window_and_rejection():
    config = WindowConfig()
    assert make_windows(np.zeros(140), 10, config)[0][:2] == (0, 14)
    with pytest.raises(InvalidAudioError, match="at least 10 seconds"):
        make_windows(np.zeros(70), 10, config)


def test_decode_bounded_wav_and_probe(tmp_path):
    path = tmp_path / "example audio.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setparams((2, 2, 8000, 0, "NONE", "not compressed"))
        wav.writeframes(np.tile(np.array([4000, 8000], dtype="<i2"), (16000, 1)).tobytes())
    samples = decode_audio(path, 16000, max_duration_seconds=1)
    assert samples.shape == (16000,)
    assert samples.dtype == np.float32
    assert np.max(np.abs(samples)) <= 1
    assert probe_duration(path) == pytest.approx(2)


def test_decode_rejects_corrupt_media(tmp_path):
    path = tmp_path / "invalid.mp4"
    path.write_bytes(b"corrupt")
    with pytest.raises(DecodeError, match="audio stream"):
        decode_audio(path, 22050)
