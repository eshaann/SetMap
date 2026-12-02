import csv
import io
import json
import shutil
import struct

import numpy as np
import pytest
import soundfile as sf

from setmap.audio import decode_audio, probe_duration
from setmap.pipeline import AnalysisError, analysis_cache_key, analysis_json, analyze_with_playback, windows_csv
from setmap.schema import Segment, WindowConfig


@pytest.mark.parametrize(
    ("duration", "requested", "bounds"),
    [
        (35, 20, (0, 35)),
        (1800, 30, (0, 1800)),
        (3600, 1800, (1800, 3600)),
        (5400, 0, (0, 1800)),
        (5400, 1200.25, (1200.25, 3000.25)),
        (5400.375, 5400, (3600.375, 5400.375)),
    ],
)
def test_segment_selection(duration, requested, bounds):
    segment = Segment.from_duration(duration, requested)
    assert (segment.start_s, segment.end_s) == bounds
    assert segment.to_relative(segment.to_absolute(7.125)) == pytest.approx(7.125)


@pytest.mark.parametrize("start,end", [(-1, 30), (30, 20), (0, 0), (0, float("inf"))])
def test_invalid_segment_bounds(start, end):
    with pytest.raises(ValueError):
        Segment(start, end)


def test_segment_cache_isolation():
    config = WindowConfig()
    first = Segment(0, 1800)
    later = Segment(1200.25, 3000.25)
    key = analysis_cache_key("audio", config, "model", segment=first)
    assert key == analysis_cache_key("audio", config, "model", segment=Segment(0.0, 1800.0))
    assert key != analysis_cache_key("audio", config, "model", segment=later)
    assert key != analysis_cache_key("audio", config, "model", segment=Segment(0, 100))
    assert key != analysis_cache_key("audio", config, "other-model", segment=first)


@pytest.fixture
def long_wave(tmp_path):
    """A 90-minute sparse PCM recording with distinguishable regions at seek points."""
    path = tmp_path / "long.wav"
    rate = 8000
    data_size = 90 * 60 * rate * 2
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF", data_size + 36, b"WAVE", b"fmt ", 16, 1, 1, rate, rate * 2, 2, 16,
        b"data", data_size,
    )
    with path.open("wb") as stream:
        stream.write(header)
        stream.truncate(len(header) + data_size)
        for start, marker in ((0, 1024), (1200.25, 4096), (3600, 8192)):
            stream.seek(len(header) + round(start * rate) * 2)
            stream.write(struct.pack("<h", marker) * rate)
    return path, rate


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="Requires FFmpeg")
@pytest.mark.parametrize("start,marker", [(0, 1024), (1200.25, 4096), (3600, 8192)])
def test_extraction_of_a_selected_30_minutes(long_wave, start, marker):
    path, _ = long_wave
    assert probe_duration(path) == pytest.approx(5400)
    segment = Segment.from_duration(5400, start)
    # Resample this test to limit memory while still checking the real FFmpeg path.
    samples = decode_audio(path, 800, start_seconds=segment.start_s, max_duration_seconds=segment.duration_s)
    assert len(samples) == 1800 * 800
    assert np.median(samples[:400]) == pytest.approx(marker / 32768, abs=1e-6)
    assert np.count_nonzero(samples[1600:2400]) == 0
    assert np.count_nonzero(samples[-800:]) == 0


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="Requires FFmpeg")
def test_pipeline_publishes_absolute_times_but_extracts_relative_pcm(long_wave, monkeypatch):
    path, rate = long_wave
    monkeypatch.setattr("setmap.pipeline._measure", lambda *args: {})
    segment = Segment(1200.25, 1212.25)
    config = WindowConfig(sample_rate=rate)
    result, pcm = analyze_with_playback(
        path, config, use_ai=False, segment=segment, source_duration_s=5400, content_hash="fixture",
    )
    assert result.duration_s == 5400
    assert result.analyzed_duration_s == 12
    assert (result.segment_start_s, result.segment_end_s) == (1200.25, 1212.25)
    for records in (result.windows, *result.feature_windows.values()):
        assert len(records) == 1
        record = records[0]
        assert (record.start_s, record.center_s, record.end_s) == (1200.25, 1206.25, 1212.25)
    exported = json.loads(analysis_json(result))
    assert (exported["segment_start_s"], exported["segment_end_s"]) == (1200.25, 1212.25)
    assert next(csv.DictReader(io.StringIO(windows_csv(result))))["start_s"] == "1200.25"
    samples, playback_rate = sf.read(io.BytesIO(pcm), dtype="float32")
    assert playback_rate == rate and len(samples) == 12 * rate
    assert samples[0] == pytest.approx(0.125)


@pytest.mark.parametrize("segment", [Segment(0, 1800.01), Segment(5390, 5410)])
def test_pipeline_rejects_invalid_selection_before_decoding(tmp_path, segment):
    with pytest.raises(AnalysisError):
        analyze_with_playback(
            tmp_path / "not-decoded.wav", WindowConfig(), use_ai=False,
            segment=segment, source_duration_s=5400, content_hash="fixture",
        )
