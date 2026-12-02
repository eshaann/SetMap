import csv
from dataclasses import replace
import io
import json
from hashlib import sha256
import shutil

import numpy as np
import pytest
import soundfile as sf

from setmap import pipeline
from setmap.audio import DecodeError, InvalidAudioError
from setmap.schema import WindowConfig


requires_ffmpeg = pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="FFmpeg and FFprobe are required"
)


@requires_ffmpeg
def test_wave_analysis_and_exports(demo_wave):
    config = WindowConfig()
    result, playback = pipeline.analyze_with_playback(demo_wave, config, use_ai=False)
    assert result.cache_key == pipeline.analysis_cache_key(sha256(demo_wave.read_bytes()).hexdigest(), config, None)
    assert result.duration_s == result.analyzed_duration_s == 45
    assert result.source_name == demo_wave.name
    assert result.model_name is None
    assert [(row.start_s, row.end_s, row.center_s) for row in result.windows] == [
        (0, 30, 15),
        (15, 45, 30),
    ]
    assert all(0 <= row.energy <= 1 for row in result.windows)
    assert all(row.ai_status == "not_run" and row.danceability is None for row in result.windows)
    assert result.windows[0].energy < result.windows[-1].energy
    assert sf.info(io.BytesIO(playback)).duration == 45

    exported = json.loads(pipeline.analysis_json(result))
    rows = list(csv.DictReader(io.StringIO(pipeline.windows_csv(result))))
    assert exported["config"]["sample_rate"] == 22050
    assert exported["windows"][0]["danceability"] is None
    assert set(rows[0]) == set(exported["windows"][0])
    assert float(rows[1]["center_s"]) == 30
    assert rows[1]["danceability"] == ""


@requires_ffmpeg
@pytest.mark.parametrize("status,exception", [
    ("unavailable", pipeline.ai_model.ModelUnavailable),
    ("error", pipeline.ai_model.ModelInferenceError),
])
def test_ai_failure_status(demo_wave, monkeypatch, status, exception):
    # Test-only adapter stub. Model scores are never synthesized by the pipeline.
    def failing_predictor(samples, sample_rate):
        assert samples.ndim == 1
        assert sample_rate == 22050
        raise exception("test adapter failure")

    monkeypatch.setattr(pipeline.ai_model, "predict_danceability", failing_predictor)
    config = replace(WindowConfig(), max_duration_seconds=30)
    result = pipeline.analyze_file(demo_wave, config)
    assert result.duration_s == 45
    assert result.analyzed_duration_s == 30
    assert result.model_name == pipeline.ai_model.MODEL_NAME
    assert result.windows[0].ai_status == status
    assert result.windows[0].danceability is None
    assert any("test adapter failure" in warning for warning in result.warnings)


@requires_ffmpeg
def test_silence_and_short_or_invalid_media(tmp_path):
    path = tmp_path / "silence.wav"
    config = WindowConfig()
    sf.write(path, np.zeros(12 * config.sample_rate), config.sample_rate)
    result = pipeline.analyze_file(path, config, use_ai=False)
    window, = result.windows
    assert window.bpm is window.key is window.camelot is None
    assert window.energy == 0
    sf.write(path, np.zeros(7 * config.sample_rate), config.sample_rate)
    with pytest.raises(InvalidAudioError, match="10 seconds"):
        pipeline.analyze_file(path, config, use_ai=False)
    path.write_bytes(b"invalid WAV")
    with pytest.raises(DecodeError, match="Could not read"):
        pipeline.analyze_file(path, config, use_ai=False)


def test_cache_identity_tracks_content_configuration_and_model():
    config = WindowConfig()
    key = pipeline.analysis_cache_key("hash", config, "weights1")
    assert key == pipeline.analysis_cache_key("hash", config, "weights1")
    assert key != pipeline.analysis_cache_key("hash2", config, "weights1")
    assert key != pipeline.analysis_cache_key("hash", replace(config, hop_seconds=5), "weights1")
    assert key != pipeline.analysis_cache_key("hash", config, "weights2")
    assert key != pipeline.analysis_cache_key("hash", config, None)


@requires_ffmpeg
def test_native_feature_bounds_and_unique_ai_events(demo_wave, monkeypatch):
    sample_counts = []

    def predictor(samples, sr):
        sample_counts.append(len(samples))
        return len(sample_counts) / 10

    monkeypatch.setattr(pipeline.ai_model, "predict_danceability", predictor)
    config = replace(WindowConfig(), ai_window_seconds=18, ai_hop_seconds=15)
    result = pipeline.analyze_file(demo_wave, config)
    native = result.feature_windows

    assert [(row.start_s, row.end_s) for row in native["bpm"]] == [(0, 45)]
    assert [(row.start_s, row.end_s) for row in native["key"]] == [(0, 45)]
    assert [row.center_s for row in native["energy"]] == [7.5, 17.5, 27.5, 37.5]
    assert [(row.start_s, row.end_s, row.center_s) for row in native["danceability"]] == [
        (0, 18, 9), (15, 33, 24), (30, 45, 37.5),
    ]
    assert sample_counts == [18 * 22050, 18 * 22050, 15 * 22050]
    assert [row.danceability for row in native["danceability"]] == [0.1, 0.2, 0.3]
    legacy_scores = [row.danceability for row in result.windows if row.ai_status == "ok"]
    assert len(legacy_scores) == len(set(legacy_scores))

    rows = list(csv.DictReader(io.StringIO(pipeline.feature_windows_csv(result))))
    assert len(rows) == sum(map(len, native.values()))
    assert [float(row["center_s"]) for row in rows if row["feature"] == "danceability"] == [9, 24, 37.5]
    assert json.loads(pipeline.analysis_json(result))["feature_windows"]["danceability"][2]["danceability"] == 0.3
