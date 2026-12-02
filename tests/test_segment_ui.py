import json

from streamlit.testing.v1 import AppTest

from setmap.charts import build_roadmap
from setmap.recognition_schema import TrackSegment
from setmap.recognition_ui import build_track_timeline
from setmap.schema import WindowFeatures


def test_section_charts_share_absolute_axis():
    start, stop = 1200.25, 1230.25
    rows = [WindowFeatures(start, stop, 1215.25, bpm=120, key="C major", camelot="8B")]
    charts = build_roadmap(rows, duration_s=stop, start_s=start)
    assert all(tuple(chart.layout.xaxis.range) == (start, stop) for chart in charts.values())
    assert tuple(charts["camelot"].data[0].base) == (start,)
    track = build_track_timeline([TrackSegment(start, stop, "unknown")], stop, 1210, start_s=start)
    assert tuple(track.layout.xaxis.range) == (start, stop)


def test_absolute_external_seek_is_once_converted_to_relative_player_time():
    app = AppTest.from_string("""
import streamlit as st
from setmap.event_ui import jump_to
from setmap.player import initialize_player
state = initialize_player("absolute", 30.0, start_s=1200.25)
st.button("Drop lead-in", on_click=jump_to, args=("absolute", 1217.75, 1230.25))
st.button("Before section", on_click=jump_to, args=("absolute", 1100.0, 1230.25))
st.json({"relative": state.position_s, "absolute": state.start_s + state.position_s})
""").run()
    app.button[0].click().run()
    assert json.loads(app.json[0].value) == {"relative": 17.5, "absolute": 1217.75}
    app.button[1].click().run()
    assert json.loads(app.json[0].value) == {"relative": 0, "absolute": 1200.25}


def test_application_reuses_embeddings_after_repeated_requests(demo_wave, monkeypatch):
    from pathlib import Path

    import numpy as np
    import streamlit as st

    from setmap import ai_model, similarity

    class Upload:
        name = "fixture.wav"
        file_id = "embedding-cache-fixture"

        def getbuffer(self):
            return demo_wave.read_bytes()

    calls = []

    def fake_embeddings(_playback, start_s):
        calls.append(start_s)
        return similarity.calculate_similarity([start_s + 5], np.ones((1, similarity.DIMENSIONS)))

    monkeypatch.setattr(st, "file_uploader", lambda *_args, **_kwargs: Upload())
    monkeypatch.setattr(ai_model, "model_unavailability_reason", lambda: "Disabled for the test")
    monkeypatch.setattr(similarity, "analyze_similarity", fake_embeddings)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30).run()
    next(widget for widget in app.checkbox if widget.label == "Run pretrained danceability model").uncheck().run()
    next(widget for widget in app.button if widget.label == "Analyze Selected Segment").click().run()
    for _ in range(2):
        next(widget for widget in app.button if widget.label == "Compute Musical Similarity").click().run()
        assert not app.exception
    next(widget for widget in app.button if widget.label == "Seek to similarity section").click().run()
    assert not app.exception
    assert calls == [0]
    assert app.session_state["setmap_playback_state"][1].pending_seek.position_s == 5
