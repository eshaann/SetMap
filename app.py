"""Streamlit entry point for SetMap."""

import hashlib
import io
import tempfile
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

import soundfile as sf
import streamlit as st

from setmap import ai_model, ui_components
from setmap.audio import DecodeError, InvalidAudioError, decode_audio, probe_duration
from setmap.camelot import key_segments, keys_csv
from setmap.event_ui import (
    clear_event_selection,
    event_controls,
    events_csv,
    events_json,
    render_event_list,
)
from setmap.events import analyze_events
from setmap.pipeline import (
    AnalysisError,
    analysis_cache_key,
    analysis_json,
    analyze_with_playback,
    feature_windows_csv,
    windows_csv,
)
from setmap.recognition import recognition_csv, recognition_json, run_recognition
from setmap.recognition_schema import TrackObservation, TrackSegment
from setmap.recognition_ui import recognition_controls, render_recognition_timeline, render_tracklist
from setmap.schema import AnalysisResult, WindowConfig
from setmap.structural_features import extract_structural_features


def _upload_path(folder: str, uploaded) -> Path:
    extension = Path(uploaded.name).suffix.lower()
    if extension not in {".wav", ".mp3", ".mp4", ".mpeg4"}:
        raise InvalidAudioError("Upload a WAV, MP3, MP4, or MPEG4 file.")
    path = Path(folder) / f"upload{extension}"
    path.write_bytes(uploaded.getbuffer())
    return path


def _decode_for_recognition(uploaded, config: WindowConfig, playback_key: str) -> tuple[AnalysisResult, bytes]:
    with tempfile.TemporaryDirectory(prefix="setmap-") as folder:
        path = _upload_path(folder, uploaded)
        duration = probe_duration(path)
        audio = decode_audio(path, config.sample_rate, max_duration_seconds=config.max_duration_seconds)
    analyzed = len(audio) / config.sample_rate
    output = io.BytesIO()
    sf.write(output, audio, config.sample_rate, format="WAV", subtype="PCM_16")
    result = AnalysisResult(Path(uploaded.name).name, max(duration or analyzed, analyzed),
                            analyzed, config, [], cache_key=playback_key)
    return result, output.getvalue()


def main() -> None:
    st.set_page_config(page_title="SetMap", layout="wide")
    st.title("SetMap")
    with st.sidebar:
        uploaded = st.file_uploader("Upload a DJ set", type=["wav", "mp3", "mp4", "mpeg4"])
        minutes = st.slider("Analyze the first N minutes", 1, 30, 15)
        with st.expander("Window settings"):
            defaults = WindowConfig()
            feature_settings = {}
            for label, prefix in (("BPM", "bpm"), ("Key", "key"), ("Energy", "energy"), ("Danceability", "ai")):
                length_field = f"{prefix}_window_seconds"
                hop_field = f"{prefix}_hop_seconds"
                length = st.number_input(f"{label} window in seconds", 10, 90, int(getattr(defaults, length_field)))
                hop = st.number_input(f"{label} hop in seconds", 1, length, min(length, int(getattr(defaults, hop_field))))
                feature_settings.update({length_field: length, hop_field: hop})
            st.caption("The legacy grid controls the compatibility export.")
            window = st.number_input("Legacy window in seconds", 10, 60, 30)
            hop = st.number_input("Legacy hop in seconds", 1, window, min(15, window))
        use_ai = st.checkbox("Run pretrained danceability model", value=True)
        if use_ai:
            reason = ai_model.model_unavailability_reason()
            st.caption(reason or f"{ai_model.MODEL_NAME} ready")
        run = st.button("Run Analysis", type="primary", disabled=uploaded is None)
        recognition_config, recognize, refresh = recognition_controls(uploaded is not None)
        event_config, event_types, show_event_overlays, lead_in = event_controls()

    if uploaded is None:
        for key in ("analysis", "recognition_results", "recognition_playback", "event_cache"):
            st.session_state.pop(key, None)
        st.info("Upload a WAV, MP3, MP4, or MPEG4 to analyze its audio.")
        return

    config = WindowConfig(
        window_seconds=window, hop_seconds=hop, max_duration_seconds=minutes * 60, **feature_settings
    )
    content_hash = hashlib.sha256(uploaded.getbuffer()).hexdigest()
    model_id = ai_model.model_identity() if use_ai else None
    cache_key = analysis_cache_key(content_hash, config, model_id)
    current = st.session_state.get("analysis")
    if current and current[0] != cache_key:
        st.session_state.pop("analysis")
        current = None

    failed = current and any(record.ai_status == "error" for record in current[1].feature_windows["danceability"])
    if run and (current is None or failed):
        progress_bar = st.progress(0, text="Decoding audio")
        try:
            with tempfile.TemporaryDirectory(prefix="setmap-") as folder:
                path = _upload_path(folder, uploaded)

                def update(done: int, total: int) -> None:
                    progress_bar.progress(done / total, text=f"Analyzed {done} of {total} feature windows")

                result, playback = analyze_with_playback(path, config, use_ai, progress=update)
            current = (cache_key, result, playback)
            st.session_state["analysis"] = current
        except (DecodeError, InvalidAudioError, AnalysisError, OSError) as exc:
            st.error(str(exc))
            return
        finally:
            progress_bar.empty()

    playback_key = f"{content_hash}:{config.sample_rate}:{config.max_duration_seconds}"
    event_cache = st.session_state.get("event_cache")
    if event_cache is not None and event_cache["playback_key"] != playback_key:
        st.session_state.pop("event_cache")
        event_cache = None

    recognition_key = (playback_key, recognition_config)
    recognized = st.session_state.get("recognition_results")
    if recognized and recognized[0] != recognition_key:
        st.session_state.pop("recognition_results")
        recognized = None
    retained = st.session_state.get("recognition_playback")
    if retained and (retained[0] != playback_key or recognition_config is None):
        st.session_state.pop("recognition_playback")
        retained = None
    if current is not None and (recognize or recognized):
        # Retain the same preview bytes when feature settings invalidate the DSP result.
        retained = (playback_key, current[1], current[2])
        st.session_state["recognition_playback"] = retained

    if recognize and recognition_config is not None:
        progress_bar = st.progress(0, text="Preparing recognition clips")
        try:
            if current:
                _, _, recognition_playback = current
            else:
                if retained is None:
                    standalone_result, recognition_playback = _decode_for_recognition(uploaded, config, playback_key)
                    retained = (playback_key, standalone_result, recognition_playback)
                    st.session_state["recognition_playback"] = retained
                else:
                    _, _, recognition_playback = retained

            def update_recognition(done: int, total: int) -> None:
                progress_bar.progress(done / max(total, 1), text=f"Checked {done} of {total} recognition clips")

            observations, segments = run_recognition(
                recognition_playback, content_hash, recognition_config, force=refresh, progress=update_recognition,
            )
            recognized = (recognition_key, observations, segments)
            st.session_state["recognition_results"] = recognized
        except (DecodeError, InvalidAudioError, OSError, RuntimeError, ValueError) as exc:
            st.error(f"Track recognition could not finish. {exc}")
        finally:
            progress_bar.empty()

    active = current or retained
    if active is None or (current is None and recognized is None):
        return

    _, result, playback = active
    result = replace(result, source_name=Path(uploaded.name).name)
    if current is not None:
        ui_components.render_header(result)
    else:
        st.subheader(result.source_name)
    navigation = replace(result, cache_key=playback_key)
    navigation_key = ui_components.timestamp_widget_key(navigation)
    selected = ui_components.select_timestamp(navigation)
    event_analysis = None
    visible_events = ()
    if event_config is not None:
        track_evidence = tuple(recognized[2]) if recognized else ()
        event_key = (event_config, track_evidence)
        try:
            if event_cache is None:
                with st.spinner("Measuring set structure"):
                    event_cache = {
                        "playback_key": playback_key,
                        "features": extract_structural_features(playback),
                    }
                st.session_state["event_cache"] = event_cache
            if event_cache.get("event_key") != event_key:
                clear_event_selection(navigation_key)
                event_cache["analysis"] = analyze_events(event_cache["features"], event_config, track_evidence)
                event_cache["event_key"] = event_key
            event_analysis = event_cache["analysis"]
            visible_events = tuple(event for event in event_analysis.events if event.type in event_types)
        except (ValueError, RuntimeError, OSError) as exc:
            st.warning(f"Set structure could not be measured. {exc}")
    counts = Counter(event.type for event in event_analysis.events) if event_analysis else Counter()
    if event_analysis is not None:
        for column, label, event_type in zip(
            st.columns(3), ("Candidate transitions", "Candidate breakdowns", "Candidate drops"),
            ("transition", "breakdown", "drop"), strict=True,
        ):
            column.metric(label, counts[event_type])
    track_segments = recognized[2] if recognized else []
    if recognized:
        st.metric("Recognized track segments", sum(segment.status == "matched" for segment in track_segments))
        _, observations, segments = recognized
        render_recognition_timeline(
            observations, segments, result.analyzed_duration_s, selected, timestamp_key=navigation_key,
        )
    key_windows = result.feature_windows.get("key", result.windows)
    keys = key_segments(key_windows, result.analyzed_duration_s) if current is not None else []
    if current is not None:
        show_raw_bpm = st.checkbox("Show raw BPM")
        ui_components.render_roadmap(
            result.windows, selected, duration_s=result.analyzed_duration_s,
            feature_windows=result.feature_windows, show_raw_bpm=show_raw_bpm,
            events=visible_events if show_event_overlays else (),
            selected_event=st.session_state.get(f"{navigation_key}_event"),
            timestamp_key=navigation_key, lead_in_s=lead_in,
        )
        ui_components.render_details(result, selected)
    ui_components.render_playback(playback, selected)
    if current is not None:
        ui_components.render_harmony(keys, key_windows, selected, result.analyzed_duration_s, navigation_key)
    if event_analysis is not None:
        render_event_list(
            visible_events, result.analyzed_duration_s,
            timestamp_key=navigation_key, lead_in_s=lead_in,
            selected_s=selected,
        )
    if recognized:
        render_tracklist(observations, segments, result.analyzed_duration_s,
                         timestamp_key=navigation_key)
    with st.sidebar:
        if current is not None:
            st.download_button("Download CSV", windows_csv(result), "windows.csv", "text/csv")
            st.download_button("Download feature CSV", feature_windows_csv(result), "features.csv", "text/csv")
            st.download_button(
                "Download JSON",
                analysis_json(
                    result, events=[asdict(event) for event in event_analysis.events] if event_analysis else [],
                    key_segments=[asdict(segment) for segment in keys],
                    recognized_tracks=[asdict(segment) for segment in track_segments],
                ),
                "analysis.json", "application/json",
            )
            st.download_button("Download key segments CSV", keys_csv(keys), "key-segments.csv", "text/csv")
        if event_analysis is not None:
            st.download_button("Download events JSON", events_json(event_analysis), "events.json", "application/json")
            st.download_button("Download events CSV", events_csv(event_analysis), "events.csv", "text/csv")
        if recognized:
            st.download_button("Download recognition JSON", recognition_json(observations, segments),
                               "recognition.json", "application/json")
            st.download_button("Download raw recognition CSV", recognition_csv(observations, TrackObservation),
                               "recognition-observations.csv", "text/csv")
            st.download_button("Download tracklist CSV", recognition_csv(segments, TrackSegment),
                               "tracklist.csv", "text/csv")


if __name__ == "__main__":
    main()
