"""Streamlit entry point for SetMap."""

import hashlib
import tempfile
from dataclasses import replace
from pathlib import Path

import streamlit as st

from setmap import ai_model, ui_components
from setmap.audio import DecodeError, InvalidAudioError
from setmap.pipeline import (
    AnalysisError,
    analysis_cache_key,
    analysis_json,
    analyze_with_playback,
    windows_csv,
)
from setmap.schema import WindowConfig


def main() -> None:
    st.set_page_config(page_title="SetMap", layout="wide")
    st.title("SetMap")
    with st.sidebar:
        uploaded = st.file_uploader("Upload a DJ set", type=["wav", "mp3", "mp4"])
        minutes = st.slider("Analyze the first N minutes", 1, 30, 15)
        with st.expander("Window settings"):
            window = st.number_input("Window length in seconds", 10, 60, 30)
            hop = st.number_input("Hop in seconds", 1, window, min(15, window))
        use_ai = st.checkbox("Run pretrained danceability model", value=True)
        if use_ai:
            reason = ai_model.model_unavailability_reason()
            st.caption(reason or f"{ai_model.MODEL_NAME} ready")
        run = st.button("Run Analysis", type="primary", disabled=uploaded is None)

    if uploaded is None:
        st.session_state.pop("analysis", None)
        st.info("Upload a WAV, MP3, or MP4 to analyze its audio.")
        return

    config = WindowConfig(window_seconds=window, hop_seconds=hop, max_duration_seconds=minutes * 60)
    content_hash = hashlib.sha256(uploaded.getbuffer()).hexdigest()
    model_id = ai_model.model_identity() if use_ai else None
    cache_key = analysis_cache_key(content_hash, config, model_id)
    current = st.session_state.get("analysis")
    if current and current[0] != cache_key:
        st.session_state.pop("analysis")
        current = None

    failed = current and any(record.ai_status == "error" for record in current[1].windows)
    if run and (current is None or failed):
        progress_bar = st.progress(0, text="Decoding audio")
        try:
            with tempfile.TemporaryDirectory(prefix="setmap-") as folder:
                extension = Path(uploaded.name).suffix.lower()
                if extension not in {".wav", ".mp3", ".mp4"}:
                    raise InvalidAudioError("Upload a WAV, MP3, or MP4 file.")
                path = Path(folder) / f"upload{extension}"
                path.write_bytes(uploaded.getbuffer())

                def update(done: int, total: int) -> None:
                    progress_bar.progress(done / total, text=f"Analyzed {done} of {total} windows")

                result, playback = analyze_with_playback(path, config, use_ai, progress=update)
            current = (cache_key, result, playback)
            st.session_state["analysis"] = current
        except (DecodeError, InvalidAudioError, AnalysisError, OSError) as exc:
            st.error(str(exc))
            return
        finally:
            progress_bar.empty()

    if current is None:
        return

    _, result, playback = current
    result = replace(result, source_name=Path(uploaded.name).name)
    ui_components.render_header(result)
    selected = ui_components.select_timestamp(result)
    ui_components.render_roadmap(result.windows, selected, duration_s=result.analyzed_duration_s)
    ui_components.render_details(result, selected)
    ui_components.render_playback(playback, selected)
    with st.sidebar:
        st.download_button("Download CSV", windows_csv(result), "windows.csv", "text/csv")
        st.download_button("Download JSON", analysis_json(result), "analysis.json", "application/json")


if __name__ == "__main__":
    main()
