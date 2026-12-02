"""Recognition integration checks with a network-free provider fixture."""

import csv
import io
import json
import shutil
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import streamlit as st
from streamlit.testing.v1 import AppTest

from setmap import recognition
from setmap.recognition_cache import RecognitionCache
from setmap.recognition_schema import RecognitionConfig, TrackObservation, TrackSegment


def _playback(duration=100):
    output = io.BytesIO()
    sf.write(output, np.zeros(duration * 8000), 8000, format="WAV")
    return output.getvalue()


def test_recognition_cache_refresh_and_separate_exports(tmp_path, monkeypatch):
    requested = []
    progress = []

    async def mock_provider(audio, sample_rate, config, *, cached, on_result):
        results = []
        for timestamp in recognition.sample_times(len(audio) / sample_rate, config):
            observation = cached.get(timestamp)
            if observation is None:
                requested.append(timestamp)
                end = min(timestamp + config.clip_s, len(audio) / sample_rate)
                if timestamp == 0:
                    observation = TrackObservation(
                        timestamp, timestamp, end, "matched",
                        track_id="demo-provider-id", title="Fixture Title", artist="Fixture Artist",
                    )
                elif timestamp == 45:
                    observation = TrackObservation(timestamp, timestamp, end, "no_match")
                else:
                    observation = TrackObservation(
                        timestamp, timestamp, end, "error", error="Fixture transient failure",
                    )
            results.append(observation)
            on_result(observation)
        return results

    monkeypatch.setattr(recognition, "recognize_samples", mock_provider)
    audio = _playback()
    digest = sha256(audio).hexdigest()
    config = RecognitionConfig()
    observations, segments = recognition.run_recognition(
        audio, digest, config, cache=RecognitionCache(tmp_path),
        progress=lambda done, total: progress.append((done, total)),
    )
    assert requested == [0, 45, 90]
    assert progress == [(0, 3), (1, 3), (2, 3), (3, 3)]
    assert [observation.status for observation in observations] == ["matched", "no_match", "error"]

    requested.clear()
    cached = recognition.run_recognition(audio, digest, config, cache=RecognitionCache(tmp_path))
    assert cached == (observations, segments)
    assert requested == [90]

    requested.clear()
    recognition.run_recognition(audio, digest, config, force=True, cache=RecognitionCache(tmp_path))
    assert requested == [0, 45, 90]

    exported = json.loads(recognition.recognition_json(observations, segments))
    assert exported["observations"][0]["track_id"] == "demo-provider-id"
    assert exported["segments"][0]["start_estimate"] == 0
    observation_csv = list(csv.DictReader(io.StringIO(recognition.recognition_csv(observations, TrackObservation))))
    segment_csv = list(csv.DictReader(io.StringIO(recognition.recognition_csv(segments, TrackSegment))))
    assert {row["status"] for row in observation_csv} == {"matched", "no_match", "error"}
    assert segment_csv[0]["artist"] == "Fixture Artist"


@pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="requires FFmpeg and FFprobe",
)
@pytest.mark.parametrize("recognize_first", [False, True])
def test_recognition_session_preserves_feature_charts_and_downloads(
    demo_wave, monkeypatch, tmp_path, recognize_first,
):
    from setmap import ai_model, events, pipeline, player, structural_features

    reports = {}
    monkeypatch.setattr(player, "_COMPONENT", lambda **kwargs: reports.get("position"))
    analysis_calls = []
    measure = pipeline.analyze_with_playback
    structure = structural_features.extract_structural_features
    derive = events.analyze_events
    structure_calls = []
    event_calls = []

    def track_analysis(*args, **kwargs):
        analysis_calls.append(True)
        return measure(*args, **kwargs)

    def track_structure(*args, **kwargs):
        structure_calls.append(True)
        return structure(*args, **kwargs)

    def track_events(*args, **kwargs):
        event_calls.append(True)
        return derive(*args, **kwargs)

    monkeypatch.setattr(pipeline, "analyze_with_playback", track_analysis)
    monkeypatch.setattr(structural_features, "extract_structural_features", track_structure)
    monkeypatch.setattr(events, "analyze_events", track_events)

    calls = []

    async def mock_provider(audio, sample_rate, config, *, cached, on_result):
        results = []
        for timestamp in recognition.sample_times(len(audio) / sample_rate, config):
            observation = cached.get(timestamp)
            if observation is None:
                calls.append(timestamp)
                observation = TrackObservation(
                    timestamp, timestamp, timestamp + config.clip_s, "matched",
                    title="Browser Fixture Track", artist="Browser Fixture Artist",
                )
            results.append(observation)
            on_result(observation)
        return results

    class Upload:
        name = "fixture.wav"

        def getbuffer(self):
            return demo_wave.read_bytes()

    monkeypatch.setenv("SETMAP_RECOGNITION_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(recognition, "recognize_samples", mock_provider)
    monkeypatch.setattr(st, "file_uploader", lambda *args, **kwargs: Upload())
    monkeypatch.setattr(ai_model, "model_unavailability_reason", lambda: "Disabled in fixture")
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(str(app_path), default_timeout=30).run()
    assert not app.exception
    assert not calls

    next(widget for widget in app.checkbox if widget.label == "Run pretrained danceability model").uncheck().run()
    if not recognize_first:
        next(widget for widget in app.button if widget.label == "Analyze Selected Segment").click().run()
        assert not app.exception
        assert len(app.get("plotly_chart")) == 6
        assert not calls

    next(widget for widget in app.checkbox if widget.label == "Enable automatic track identification").check().run()
    next(widget for widget in app.button if widget.label == "Recognize Tracks").click().run()
    assert not app.exception
    assert calls == [0]
    if recognize_first:
        assert len(app.get("plotly_chart")) == 1
        assert app.session_state["setmap_playback_state"][1].position_s == 0
        labels = {widget.proto.label for widget in app.get("download_button")}
        assert labels == {"Download recognition JSON", "Download raw recognition CSV", "Download tracklist CSV",
                          "Download events JSON", "Download events CSV"}
        next(widget for widget in app.button if widget.label == "Analyze Selected Segment").click().run()
        assert not app.exception
        assert calls == [0]

    assert len(app.get("plotly_chart")) == 7
    assert "Browser Fixture Track" in [widget.value for widget in app.text]

    assert not any(widget.label == "Timestamp in seconds" for widget in app.slider)
    before = (len(analysis_calls), len(structure_calls), len(event_calls))
    for serial, position in enumerate((3.5, 5.75, 10.25), 1):
        reports["position"] = {"position_s": position, "duration_s": 24, "playing": True,
                               "seek_revision": 0, "serial": serial, "origin": "playback"}
        app.run()
    assert (len(analysis_calls), len(structure_calls), len(event_calls)) == before
    assert not app.exception
    assert calls == [0]
    assert app.session_state["setmap_playback_state"][1].position_s == 10.25
    labels = {widget.proto.label for widget in app.get("download_button")}
    assert {"Download CSV", "Download feature CSV", "Download JSON", "Download recognition JSON",
            "Download raw recognition CSV", "Download tracklist CSV"} <= labels

    next(widget for widget in app.button if widget.label == "Recognize Tracks").click().run()
    assert calls == [0]
    next(widget for widget in app.checkbox if widget.label == "Refresh cached results").check().run()
    next(widget for widget in app.button if widget.label == "Recognize Tracks").click().run()
    assert not app.exception
    assert calls == [0, 0]

    next(widget for widget in app.number_input if widget.label == "BPM hop in seconds").set_value(10).run()
    assert not app.exception
    assert calls == [0, 0]
    assert len(analysis_calls) == 1
    assert len(app.get("plotly_chart")) == 1
    assert "Browser Fixture Track" in [widget.value for widget in app.text]
    assert app.session_state["setmap_playback_state"][1].position_s == 10.25
    labels = {widget.proto.label for widget in app.get("download_button")}
    assert labels == {"Download recognition JSON", "Download raw recognition CSV", "Download tracklist CSV",
                          "Download events JSON", "Download events CSV"}
