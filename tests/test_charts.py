import json

from streamlit.testing.v1 import AppTest

from setmap.charts import build_roadmap
from setmap.schema import WindowFeatures
from setmap.ui_components import window_at_timestamp


def test_roadmap_uses_common_time_scale_and_preserves_missing_values():
    windows = [
        WindowFeatures(0, 30, 15, bpm=128.0, key="C major", camelot="8B", energy=0.0),
        WindowFeatures(15, 45, 30, ai_status="unavailable"),
        WindowFeatures(30, 60, 45, bpm=126.0, danceability=0.8, ai_status="ok"),
    ]

    roadmap = build_roadmap(windows)

    assert list(roadmap) == ["bpm", "energy", "camelot", "danceability"]
    assert all(tuple(figure.layout.xaxis.range) == (0, 60) for figure in roadmap.values())
    assert tuple(roadmap["bpm"].data[0].y) == (128.0, None, 126.0)
    assert not roadmap["bpm"].data[0].connectgaps
    assert tuple(roadmap["energy"].data[0].y) == (0.0, None, None)
    assert tuple(roadmap["danceability"].data[0].y) == (0.8,)
    assert tuple(roadmap["danceability"].data[0].x) == (45,)
    assert roadmap["danceability"].data[0].mode == "markers"
    assert roadmap["camelot"].data[0].text == ("8B", "")
    assert roadmap["camelot"].data[0].base == (0, 22.5)


def test_empty_roadmap_builds_without_invalid_axis_range():
    roadmap = build_roadmap([])

    assert all(tuple(figure.layout.xaxis.range) == (0, 1) for figure in roadmap.values())
    assert roadmap["danceability"].layout.annotations[0].text == "No model predictions"


def test_camelot_strip_merges_measured_segments_without_hiding_uncertainty():
    windows = [
        WindowFeatures(0, 30, 15, key="C major", camelot="8B", key_confidence=0.5),
        WindowFeatures(15, 45, 30, key="C major", camelot="8B", key_confidence=0.7),
        WindowFeatures(30, 60, 45, raw_key="G major", raw_camelot="9B"),
        WindowFeatures(45, 75, 60, key="C major", camelot="8B", key_confidence=0.8),
    ]

    roadmap = build_roadmap(windows, duration_s=80.0)
    strip = roadmap["camelot"].data[0]

    assert tuple(roadmap["camelot"].layout.xaxis.range) == (0, 80)
    assert strip.text == ("8B", "", "8B", "")
    assert strip.base == (0, 37.5, 52.5, 75)
    assert strip.x == (37.5, 15, 22.5, 5)
    assert strip.customdata[0][2:4] == ["0:00", "0:37.5"]
    assert "60%" in strip.customdata[0][4]
    assert strip.customdata[1][0] == "Unknown"
    assert window_at_timestamp(windows, 45).raw_camelot == "9B"


def test_feature_traces_use_true_centers_and_hide_non_inferred_scores():
    features = {
        "bpm": [WindowFeatures(0, 40, 20, bpm=127, raw_bpm=84)],
        "key": [],
        "energy": [WindowFeatures(0, 10, 5, energy=0.2, smoothed_energy=0.4)],
        "danceability": [
            WindowFeatures(0, 30, 15, danceability=0.97, ai_status="ok"),
            WindowFeatures(30, 55, 42.5, danceability=0.1, ai_status="not_run"),
        ],
    }

    roadmap = build_roadmap([], feature_windows=features, show_raw_bpm=True)
    assert all(tuple(figure.layout.xaxis.range) == (0, 55) for figure in roadmap.values())
    assert tuple(roadmap["bpm"].data[0].x) == (20,)
    assert tuple(roadmap["bpm"].data[1].y) == (84,)
    assert len(build_roadmap([], feature_windows=features)["bpm"].data) == 1
    assert tuple(roadmap["energy"].data[1].x) == (5,)
    assert tuple(roadmap["energy"].data[1].y) == (0.4,)
    assert tuple(roadmap["danceability"].data[0].x) == (15,)
    assert tuple(roadmap["danceability"].data[0].y) == (0.97,)


def test_timestamp_selection_uses_closest_covering_window():
    first = WindowFeatures(0, 30, 15)
    second = WindowFeatures(15, 45, 30)

    assert window_at_timestamp([first, second], 0) is first
    assert window_at_timestamp([first, second], 22) is first
    assert window_at_timestamp([first, second], 22.5) is second
    assert window_at_timestamp([first, second], 44) is second
    assert window_at_timestamp([first, second], 45) is None


def test_playback_positions_update_details_cursors_and_wheel_at_boundaries():
    app = AppTest.from_string(
        """
import streamlit as st

from setmap.camelot import key_segments
from setmap.schema import AnalysisResult, WindowConfig, WindowFeatures
from setmap.ui_components import prepare_roadmap, render_details, render_harmony, render_roadmap

result = AnalysisResult("Demo", 9, 9, WindowConfig(), [])
result.feature_windows = {
    "bpm": [
        WindowFeatures(0, 4.25, 2.125, bpm=120, raw_bpm=119.6, bpm_confidence=0.8),
        WindowFeatures(4.25, 9, 6.625, bpm=130),
    ],
    "key": [
        WindowFeatures(0, 3, 1.5, camelot="8B", key="C major", key_confidence=0.75),
        WindowFeatures(3, 5, 4, raw_camelot="9B", raw_key="G major", key_status="ambiguous"),
        WindowFeatures(5, 9, 7, camelot="9B", key="G major", key_confidence=0.8),
    ],
    "energy": [
        WindowFeatures(0, 2, 1, energy=0.20),
        WindowFeatures(2, 9, 5.5, energy=0.61, smoothed_energy=0.55),
    ],
    "danceability": [
        WindowFeatures(0, 3, 1.5, danceability=0.33, ai_status="ok"),
        WindowFeatures(3, 5, 4, danceability=0.1, ai_status="not_run"),
        WindowFeatures(6, 9, 7.5, danceability=0.93, ai_status="ok"),
    ],
}
selected = st.session_state.get("playback_position", 1.75)
prepared = prepare_roadmap(result.windows, duration_s=9, feature_windows=result.feature_windows)
render_details(result, selected)
render_roadmap(result.windows, selected, duration_s=9,
               feature_windows=result.feature_windows, prepared=prepared)
keys = result.feature_windows["key"]
render_harmony(key_segments(keys, 9), keys, selected, 9, "demo_navigation")
"""
    ).run()

    for position, expected, wheel in [
        (1.75, ["120.0", "8B", "0.20", "0.33"], "8B"),
        (3.1, ["120.0", "Unknown", "0.61", "Unknown"], "Unknown"),
        (4.25, ["130.0", "Unknown", "0.61", "Unknown"], "Unknown"),
        (5.5, ["130.0", "9B", "0.61", "Unknown"], "9B"),
        (6.0, ["130.0", "9B", "0.61", "0.93"], "9B"),
        (9.0, ["130.0", "9B", "0.61", "0.93"], "9B"),
    ]:
        app.session_state["playback_position"] = position
        app.run()
        assert not app.exception
        assert [metric.value for metric in app.metric] == expected
        specs = [json.loads(chart.proto.spec) for chart in app.get("plotly_chart")]
        assert len(specs) == 5
        for spec in specs[:4]:
            cursor = spec["layout"]["shapes"][-1]
            assert cursor["x0"] == cursor["x1"] == position
        assert specs[4]["layout"]["annotations"][0]["text"] == wheel
        if position == 3.1:
            assert any("Not run" in caption.value for caption in app.caption)
        if position == 5.5:
            assert any("No model window covers this time" in caption.value for caption in app.caption)


def test_roadmap_updates_prepared_charts_without_rebuilding(monkeypatch):
    from setmap.event_schema import SetEvent
    from setmap.ui_components import prepare_roadmap, render_roadmap

    windows = [WindowFeatures(0, 9, 4.5, energy=0.61)]
    events = (SetEvent("breakdown", 1, 1, 3, 0.75, {}, "Fixture", event_id="event"),)
    prepared = prepare_roadmap(windows, duration_s=9, events=events)

    def unexpected_rebuild(*args, **kwargs):
        raise AssertionError("Playback rebuilt the roadmap")

    monkeypatch.setattr("setmap.ui_components.build_roadmap", unexpected_rebuild)
    monkeypatch.setattr("setmap.ui_components.st.plotly_chart", lambda *args, **kwargs: None)
    for position, opacity in [(1.25, 0.27), (4.5, 0.13)]:
        render_roadmap(windows, position, duration_s=9, events=events, prepared=prepared)
        energy = prepared.figures["energy"]
        assert energy.layout.shapes[0].opacity == opacity
        assert energy.layout.shapes[-1].x0 == position


def test_header_summary_uses_reliable_observations_and_successful_inferences():
    app = AppTest.from_string(
        """
from setmap.schema import AnalysisResult, WindowConfig, WindowFeatures
from setmap.ui_components import render_header

result = AnalysisResult("Demo", 90, 60, WindowConfig(), [WindowFeatures(0, 60, 30)])
result.feature_windows = {
    "bpm": [
        WindowFeatures(0, 30, 15, bpm=80, bpm_confidence=0.39),
        WindowFeatures(15, 45, 30, bpm=128, bpm_confidence=0.8),
        WindowFeatures(30, 60, 45, bpm=130, bpm_confidence=0.7),
    ],
    "key": [
        WindowFeatures(0, 30, 15, camelot="8B", key_confidence=0.6, key_status="measured"),
        WindowFeatures(15, 45, 30, camelot="9B", key_confidence=0.8, key_status="neighbor_supported"),
    ],
    "energy": [
        WindowFeatures(0, 10, 5, energy=0.25),
        WindowFeatures(10, 20, 15, energy=0.6),
    ],
    "danceability": [
        WindowFeatures(0, 30, 15, danceability=0.99, ai_status="ok"),
        WindowFeatures(30, 60, 45, ai_status="unavailable"),
    ],
}
render_header(result)
"""
    ).run()
    assert not app.exception
    assert [metric.value for metric in app.metric] == ["1:30", "129.0", "8B", "0:15", "1", "1"]
