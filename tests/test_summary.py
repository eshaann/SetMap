import io
import json

import pytest

from setmap import summary
from setmap.chapters import generate_chapters
from setmap.event_schema import SetEvent
from setmap.recognition_schema import TrackSegment
from setmap.schema import AnalysisResult, WindowConfig, WindowFeatures


@pytest.fixture
def evidence():
    row = WindowFeatures(
        1200, 1260, 1230, bpm=128, bpm_confidence=0.8, energy=0.28,
        danceability=0.73, ai_status="ok", camelot="8A", key_confidence=0.8,
    )
    result = AnalysisResult("fixture", 5400, 60, WindowConfig(), [row], segment_start_s=1200)
    drop = SetEvent("drop", 1220, 1219, 1221, 0.8, {}, "Measured rise")
    track = TrackSegment(1199, 1265, "matched", title="Recognized title", artist="Fixture artist")
    return result, generate_chapters(result, (drop,), (track,)), (drop,), (track,)


def test_deterministic_grounded_summary_and_input(evidence):
    result = summary.generate_summary(*evidence)
    assert result.source == "deterministic"
    assert "20:00–21:00" in result.text
    assert "128 BPM" in result.text
    assert "1 drop candidate" in result.text
    assert "8A" in result.text
    assert "0.73" in result.text
    payload = summary.summary_input(*evidence)
    assert payload["segment_start_s"] == 1200
    assert payload["source_duration_s"] == 5400
    (recognized,) = payload["recognition_samples"]
    assert recognized["start_s"] == 1200
    assert recognized["end_s"] == 1260


class _OllamaFixture:
    def __init__(self, response):
        self.response = response

    def open(self, request, timeout):
        assert request.full_url == "http://127.0.0.1:11434/api/generate"
        assert request.method == "POST"
        payload = json.loads(request.data)
        assert payload["format"]["properties"]["fact_ids"]["type"] == "array"
        assert "Recognized title" in payload["prompt"]
        assert "20:00" in payload["prompt"]
        return io.BytesIO(json.dumps({"done": True, "response": self.response}).encode())


def test_ollama_uses_only_validated_measured_facts(evidence, monkeypatch):
    monkeypatch.setattr(
        summary, "build_opener",
        lambda *_: _OllamaFixture('{"fact_ids":["tempo_range","chapter_01"]}'),
    )
    result = summary.generate_summary(*evidence, model="local-mini:3b")
    assert result.source == "ollama"
    assert result.model == "local-mini:3b"
    assert "128 BPM" in result.text
    assert "20:00–21:00" in result.text


@pytest.mark.parametrize("output", ["not JSON", '{"fact_ids":["invented","chapter_01"]}',
                                    '{"fact_ids":["chapter_01","chapter_01"]}',
                                    '{"fact_ids":["chapter_01","tempo_range"],"genre":"invented"}'])
def test_malformed_or_unsupported_output_falls_back(evidence, monkeypatch, output):
    monkeypatch.setattr(summary, "build_opener", lambda *_: _OllamaFixture(output))
    fallback = summary.generate_summary(*evidence)
    result = summary.generate_summary(*evidence, model="local-mini:3b")
    assert (result.source, result.text) == ("deterministic", fallback.text)
    assert result.warning


def test_unavailable_model_and_cloud_tag_fall_back(evidence, monkeypatch):
    class Offline:
        def open(self, request, timeout):
            raise ConnectionRefusedError

    monkeypatch.setattr(summary, "build_opener", lambda *_: Offline())
    for model in ("local-mini:3b", "remote:cloud"):
        result = summary.generate_summary(*evidence, model=model)
        assert result.source == "deterministic"
        assert result.warning
    result, *_ = evidence
    no_records = summary.generate_summary(result, [])
    assert no_records.source == "deterministic"
    assert "0 chapters" in no_records.text


def test_cache_key_varies_with_measurements_and_model(evidence):
    result, chapters, events, tracks = evidence
    baseline = summary.summary_cache_key(*evidence)
    assert baseline == summary.summary_cache_key(*evidence)
    assert baseline != summary.summary_cache_key(*evidence, model="local-mini:3b")
    assert baseline != summary.summary_cache_key(result, chapters, events, ())
    assert baseline != summary.summary_cache_key(result, chapters, (), tracks)
