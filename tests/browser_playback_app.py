"""Test-only Streamlit fixture for deterministic browser playback assertions."""

import io

import numpy as np
import soundfile as sf
import streamlit as st

from app import _audio_url, _playback_dashboard
from setmap.camelot import key_segments
from setmap.event_schema import SetEvent
from setmap.player import initialize_player
from setmap.recognition_schema import TrackObservation, TrackSegment
from setmap.schema import AnalysisResult, WindowConfig, WindowFeatures
from setmap.ui_components import prepare_roadmap


@st.cache_data
def demo_audio(duration: int, tone: int) -> bytes:
    sr = 22050
    samples = np.arange(sr * duration, dtype=np.float32)
    audio = 0.10 * np.sin(samples * (2 * np.pi * tone / sr))
    output = io.BytesIO()
    sf.write(output, audio, sr, format="WAV", subtype="PCM_16")
    return output.getvalue()


st.title("SetMap test fixture")
st.session_state["fixture_full_runs"] = st.session_state.get("fixture_full_runs", 0) + 1
st.caption(f"Full fixture runs: {st.session_state.fixture_full_runs}")
replacement = st.checkbox("Use second recording")
show_raw = st.checkbox("Show raw BPM")
duration = 24 if replacement else 245
key = f"fixture:{duration}"
rows = [
    WindowFeatures(0, 4, 2, bpm=122, raw_bpm=121, bpm_confidence=0.8, key="C major",
                   camelot="8B", key_confidence=0.7, energy=0.2, smoothed_energy=0.25,
                   danceability=0.4, ai_status="ok"),
    WindowFeatures(4, 9, 6.5, bpm=132, bpm_confidence=0.9, key="G major",
                   camelot="9B", key_confidence=0.8, energy=0.7, smoothed_energy=0.55,
                   danceability=0.81, ai_status="ok"),
    WindowFeatures(9, duration, (9 + duration) / 2, bpm=138, energy=0.4, ai_status="unavailable"),
]
result = AnalysisResult("Browser fixture", duration, duration, WindowConfig(), rows)
drop = SetEvent("drop", 17.5, 16.5, 20, 0.8, {"rms_increase": 0.8}, "Fixture drop", event_id="drop")
events = (drop,)
recognized = (
    [TrackObservation(12.25, 12.25, 20, "matched", title="Test track", artist="Fixture artist")],
    [TrackSegment(0, 12, "unknown"), TrackSegment(
        12, duration, "matched", title="Test track", artist="Fixture artist", first_detection=12.25,
        last_detection=12.25, detection_count=1, confidence="low",
    )],
)
initialize_player(key, duration)
_playback_dashboard(
    _audio_url(demo_audio(duration, 330 if replacement else 220)), key, result,
    prepared_roadmap=prepare_roadmap(rows, duration_s=duration, show_raw_bpm=show_raw, events=events),
    keys=key_segments(rows, duration), recognition=recognized, events=events, overlays=events, lead_in=7,
)
