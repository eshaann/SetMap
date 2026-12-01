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
    assert tuple(roadmap["danceability"].data[0].y) == (None, None, 0.8)
    assert roadmap["danceability"].data[0].mode == "markers"
    assert roadmap["camelot"].data[0].text == ("8B", "Unknown", "Unknown")
    assert roadmap["camelot"].data[0].base == (0, 22.5, 37.5)


def test_empty_roadmap_builds_without_invalid_axis_range():
    roadmap = build_roadmap([])

    assert all(tuple(figure.layout.xaxis.range) == (0, 1) for figure in roadmap.values())
    assert roadmap["danceability"].layout.annotations[0].text == "No model predictions"


def test_camelot_strip_suppresses_isolated_change_without_editing_records():
    windows = [
        WindowFeatures(0, 30, 15, key="C major", camelot="8B"),
        WindowFeatures(15, 45, 30, key="G major", camelot="9B"),
        WindowFeatures(30, 60, 45, key="C major", camelot="8B"),
    ]

    roadmap = build_roadmap(windows, duration_s=65.0)
    strip = roadmap["camelot"].data[0]

    assert tuple(roadmap["camelot"].layout.xaxis.range) == (0, 65)
    assert strip.text == ("8B", "Unknown", "8B")
    assert strip.customdata[1][1] == "Isolated key change"
    assert window_at_timestamp(windows, 30).camelot == "9B"


def test_timestamp_selection_uses_closest_covering_window():
    first = WindowFeatures(0, 30, 15)
    second = WindowFeatures(15, 45, 30)

    assert window_at_timestamp([first, second], 0) is first
    assert window_at_timestamp([first, second], 22) is first
    assert window_at_timestamp([first, second], 22.5) is second
    assert window_at_timestamp([first, second], 44) is second
    assert window_at_timestamp([first, second], 45) is None


def test_timestamp_control_updates_details_charts_and_playback_offset():
    app = AppTest.from_string(
        """
from setmap.schema import AnalysisResult, WindowConfig, WindowFeatures
from setmap.ui_components import render_details, render_playback, render_roadmap, select_timestamp

result = AnalysisResult("Demo", 90, 90, WindowConfig(), [
    WindowFeatures(0, 30, 15, bpm=120),
    WindowFeatures(55, 85, 70, bpm=130),
])
selected = select_timestamp(result)
render_details(result, selected)
render_playback(b"test audio bytes", selected)
render_roadmap(result.windows, selected, duration_s=result.analyzed_duration_s)
"""
    ).run()
    assert not app.exception
    assert app.metric[0].value == "120.0"

    app.slider[0].set_value(60).run()

    assert not app.exception
    assert app.metric[0].value == "130.0"
    assert app.get("audio")[0].proto.start_time == 60
    assert len(app.get("plotly_chart")) == 4
    for chart in app.get("plotly_chart"):
        cursor = json.loads(chart.proto.spec)["layout"]["shapes"][0]
        assert cursor["x0"] == cursor["x1"] == 60
