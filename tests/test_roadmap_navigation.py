import json

from streamlit.testing.v1 import AppTest


def test_event_filter_and_key_navigation_share_player_cursor():
    app = AppTest.from_string("""
from setmap.camelot import key_segments
from setmap.event_schema import SetEvent
from setmap.event_ui import event_controls, render_event_list
from setmap.schema import AnalysisResult, WindowConfig, WindowFeatures
from setmap.player import render_synced_player
from setmap.ui_components import render_harmony, render_roadmap

rows = [WindowFeatures(0, 20, 10), WindowFeatures(20, 50, 35, camelot="8B", key_confidence=0.8)]
result = AnalysisResult("demo", 50, 50, WindowConfig(), rows)
drop = SetEvent("drop", 38.25, 36, 40, 0.7, {"rms_increase": 0.7}, "Example drop", event_id="drop1")
config, types, show, lead = event_controls()
key = "fixture"
selected = render_synced_player("/media/demo.wav", 50, key=key).position_s
events = (drop,) if config and "drop" in types else ()
render_roadmap(rows, selected, duration_s=50, events=events if show else ())
render_harmony(key_segments(rows, 50), rows, selected, 50, key)
render_event_list(events, 50, timestamp_key=key, lead_in_s=lead, selected_s=selected)
""").run()
    assert not app.exception
    assert "Unknown or uncertain" in app.markdown[0].value

    app.button(key="seek_drop1").click().run()
    assert not app.exception
    assert not any(slider.label == "Timestamp in seconds" for slider in app.slider)
    assert app.session_state["setmap_playback_state"][1].pending_seek.position_s == 31.25
    assert "8B · C major" in app.markdown[0].value
    charts = [json.loads(chart.proto.spec) for chart in app.get("plotly_chart")]
    assert all(chart["layout"]["shapes"][-1]["x0"] == 31.25 for chart in charts[:4])
    assert charts[1]["data"][-1]["name"] == "Drop"

    app.multiselect[0].unselect("drop").run()
    assert not app.exception
    assert not any(button.key == "seek_drop1" for button in app.button)
    assert json.loads(app.get("plotly_chart")[1].proto.spec)["data"][-1]["name"] == "Measured"
    app.selectbox[1].select_index(1).run()
    next(button for button in app.button if button.label == "Seek to key segment").click().run()
    assert not app.exception
    assert app.session_state["setmap_playback_state"][1].pending_seek.position_s == 20
