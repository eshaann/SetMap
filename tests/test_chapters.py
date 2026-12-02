from dataclasses import replace

import pytest

from setmap.chapters import generate_chapters
from setmap.event_schema import SetEvent
from setmap.recognition_schema import TrackSegment
from setmap.schema import AnalysisResult, WindowConfig, WindowFeatures


def _result(energies, *, start=1200):
    rows = [
        WindowFeatures(
            start + index * 15, start + (index + 1) * 15, start + (index + 0.5) * 15,
            bpm=128, bpm_confidence=0.8, camelot="8A", key_confidence=0.8,
            energy=energy, danceability=0.9, ai_status="error",
        )
        for index, energy in enumerate(energies)
    ]
    return AnalysisResult("fixture", 5400, len(rows) * 15, WindowConfig(), rows, segment_start_s=start)


def test_stable_features_produce_one_absolute_chapter_without_fabricated_danceability():
    result = _result([0.5] * 30)
    (chapter,) = generate_chapters(result)
    assert (chapter.start_time, chapter.end_time) == (1200, 1650)
    assert chapter.label == "Steady energy"
    assert chapter.evidence["camelot"] == "8A"
    assert chapter.evidence["bpm_median"] == 128
    assert chapter.evidence["danceability_median"] is None
    assert "MusiCNN" not in chapter.description


def test_gradual_buildup_is_described_with_measured_trend():
    result = _result([0.22 + index * 0.015 for index in range(30)])
    (chapter,) = generate_chapters(result)
    assert chapter.label == "Building momentum"
    assert chapter.evidence["energy_trend"] == "rising"
    assert chapter.evidence["energy_change"] > 0.1


def test_sustained_peaks_and_breakdown_produce_ordered_minimum_length_chapters():
    result = _result([0.35]*8 + [0.82]*8 + [0.13]*8 + [0.86]*8 + [0.30]*8)
    breakdown = SetEvent("breakdown", 1440, 1440, 1560, 0.95, {}, "Measured drop in energy")
    drop = SetEvent("drop", 1560, 1559, 1561, 0.85, {}, "Measured rise")
    track = TrackSegment(1380, 1530, "matched", title="Recognized title", artist="Fixture artist")
    chapters = generate_chapters(result, (breakdown, drop), (track,), min_duration_s=90)
    assert len(chapters) >= 4
    assert chapters[0].start_time == 1200
    assert chapters[-1].end_time == 1800
    assert all(chapter.end_time - chapter.start_time >= 90 for chapter in chapters)
    assert all(a.end_time == b.start_time for a, b in zip(chapters, chapters[1:]))
    assert any(chapter.label == "Breakdown passage" for chapter in chapters)
    assert sum(chapter.evidence["events"].get("drop", 0) for chapter in chapters) == 1
    assert any(chapter.evidence["recognized_track_spans"] for chapter in chapters)


def test_short_and_missing_features_are_safe():
    result = _result([None, None])
    result.windows = [
        replace(row, bpm_confidence=0.1, key_confidence=0.1, ai_status="not_run")
        for row in result.windows
    ]
    (chapter,) = generate_chapters(result, min_duration_s=90)
    assert chapter.end_time - chapter.start_time == 30
    assert chapter.evidence["energy_median"] is None
    assert chapter.evidence["camelot"] is None
    assert chapter.evidence["bpm_median"] is None
    assert "No reliable measurements" in chapter.description
    with pytest.raises(ValueError):
        generate_chapters(result, min_duration_s=float("nan"))
