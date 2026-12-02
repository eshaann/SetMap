from streamlit.testing.v1 import AppTest

from setmap.recognition_schema import TrackSegment
from setmap.recognition_ui import build_track_timeline


def test_recognition_timeline_uses_shared_axis_and_marks_uncertainty():
    figure = build_track_timeline(
        [
            TrackSegment(0, 30, "unknown"),
            TrackSegment(30, 55, "transition"),
            TrackSegment(
                55, 90, "matched", title="Track <A>", artist="Artist & Band",
                first_detection=60, last_detection=75, detection_count=2, confidence="medium",
            ),
        ],
        duration_s=90,
        selected_s=64,
    )
    assert tuple(figure.layout.xaxis.range) == (0, 90)
    assert figure.layout.shapes[0].x0 == 64
    assert tuple(figure.data[0].base) == (0, 30, 55)
    assert tuple(figure.data[0].text) == ("Unknown", "Possible transition", "Track &lt;A&gt;")
    assert tuple(figure.data[0].customdata[-1][1:]) == (
        "Artist &amp; Band", "0:55", "1:30", "1:00", "1:15", 2, "medium",
    )


def test_tracklist_jump_updates_shared_slider_and_audio_player():
    app = AppTest.from_string("""
from setmap.recognition_schema import TrackObservation, TrackSegment
from setmap.recognition_ui import render_recognition
from setmap.schema import AnalysisResult, WindowConfig
from setmap.ui_components import render_playback, select_timestamp, timestamp_widget_key

result = AnalysisResult("demo.wav", 90, 90, WindowConfig(), [])
selected = select_timestamp(result)
render_recognition(
    [TrackObservation(60, 60, 72, "matched", title="Fixture track", artist="Fixture artist")],
    [TrackSegment(0, 50, "unknown"),
     TrackSegment(50, 90, "matched", title="Fixture track", artist="Fixture artist", first_detection=60)],
    90, selected, timestamp_key=timestamp_widget_key(result),
)
render_playback(b"test audio", selected)
""").run()
    assert not app.exception
    assert "Fixture track" in [field.value for field in app.text]
    assert "Fixture artist" in [field.value for field in app.text]
    app.button(key="track_jump_0").click().run()
    assert not app.exception
    assert app.slider[0].value == 60
    assert app.get("audio")[0].proto.start_time == 60


def test_recognition_settings_are_opt_in_and_disable_run_without_upload():
    app = AppTest.from_string("""
import streamlit as st
from setmap.recognition_ui import recognition_controls

config, _, _ = recognition_controls(False)
st.text("Off" if config is None else str(config.interval_s))
""").run()
    assert not app.exception
    assert app.text[-1].value == "Off"
    assert not app.button
    app.checkbox[0].check().run()
    assert not app.exception
    assert app.text[-1].value == "45"
    assert app.button[0].proto.disabled
