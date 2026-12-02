"""Streamlit entry point for SetMap."""

import hashlib
import io
import json
import os
import tempfile
from collections import Counter, OrderedDict
from dataclasses import asdict, replace
from pathlib import Path

import soundfile as sf
import streamlit as st
from streamlit import runtime

from setmap import ai_model, similarity, ui_components
from setmap.advanced_ui import advanced_collections, render_chapters, render_similarity, rows_csv
from setmap.audio import DecodeError, InvalidAudioError, decode_audio, probe_duration
from setmap.camelot import KeySegment, key_segments, keys_csv
from setmap.chapters import generate_chapters
from setmap.charts import _base_figure, format_timestamp
from setmap.event_schema import SetEvent
from setmap.event_ui import (
    clear_event_selection,
    event_controls,
    events_csv,
    events_json,
    render_event_list,
)
from setmap.events import analyze_events
from setmap.harmony import analyze_harmonic_progression, analyze_transition_harmony, render_harmony_progression
from setmap.pipeline import (
    AnalysisError,
    analysis_cache_key,
    analysis_json,
    analyze_with_playback,
    feature_windows_csv,
    windows_csv,
)
from setmap.player import initialize_player, render_synced_player, reset_player
from setmap.recognition import recognition_csv, recognition_json, run_recognition
from setmap.recognition_schema import TrackObservation, TrackSegment
from setmap.recognition_ui import recognition_controls, render_recognition_timeline, render_tracklist
from setmap.schema import MAX_SEGMENT_SECONDS, AnalysisResult, Segment, WindowConfig
from setmap.structural_features import extract_structural_features
from setmap.summary import generate_summary, summary_cache_key


def _upload_path(folder: str, uploaded) -> Path:
    extension = Path(uploaded.name).suffix.lower()
    if extension not in {".wav", ".mp3", ".mp4", ".mpeg4"}:
        raise InvalidAudioError("Upload a WAV, MP3, MP4, or MPEG4 file.")
    path = Path(folder) / f"upload{extension}"
    path.write_bytes(uploaded.getbuffer())
    return path


def _decode_for_recognition(uploaded, config: WindowConfig, playback_key: str,
                            segment: Segment | None, source_duration: float | None) -> tuple[AnalysisResult, bytes]:
    with tempfile.TemporaryDirectory(prefix="setmap-") as folder:
        path = _upload_path(folder, uploaded)
        audio = decode_audio(
            path, config.sample_rate, max_duration_seconds=segment.duration_s if segment else config.max_duration_seconds,
            start_seconds=segment.start_s if segment else 0,
        )
    analyzed = len(audio) / config.sample_rate
    output = io.BytesIO()
    sf.write(output, audio, config.sample_rate, format="WAV", subtype="PCM_16")
    start = segment.start_s if segment else 0
    result = AnalysisResult(Path(uploaded.name).name, max(source_duration or 0, start + analyzed),
                            analyzed, config, [], cache_key=playback_key, segment_start_s=start)
    return result, output.getvalue()


def _shift_time(record, offset, *fields):
    return replace(record, **{
        field: getattr(record, field) + offset for field in fields if getattr(record, field) is not None
    })


def _shift_event(event, offset):
    shifted = _shift_time(event, offset, "timestamp", "start_time", "end_time")
    absolute_evidence = {"previous_detection_s", "next_detection_s", "novelty_peak_s"}
    return replace(shifted, evidence={
        key: value + offset if key in absolute_evidence else value
        for key, value in event.evidence.items()
    })


def _select_segment(uploaded):
    upload_key = getattr(uploaded, "file_id", None) or hashlib.sha256(uploaded.getbuffer()).hexdigest()
    cached = st.session_state.get("recording_metadata")
    if cached is None or cached[0] != upload_key:
        with tempfile.TemporaryDirectory(prefix="setmap-probe-") as folder:
            duration = probe_duration(_upload_path(folder, uploaded))
        cached = (upload_key, hashlib.sha256(uploaded.getbuffer()).hexdigest(), duration)
        st.session_state["recording_metadata"] = cached
    _, content_hash, duration = cached
    if duration is None:
        st.caption("Recording duration is unavailable. Analyze up to 30 minutes from the beginning.")
        return content_hash, duration, None
    start_limit = max(0.0, duration - MAX_SEGMENT_SECONDS)
    start = 0.0
    if start_limit > 0:
        start = st.number_input(
            "Segment start in seconds", min_value=0.0, max_value=start_limit, value=0.0,
            step=0.001, format="%.3f", key=f"segment_start:{upload_key}",
        )
    segment = Segment.from_duration(duration, start)
    st.caption(f"Recording {format_timestamp(duration, precise=True)}")
    st.caption(f"Selected {format_timestamp(segment.start_s, precise=True)}–"
               f"{format_timestamp(segment.end_s, precise=True)}")
    if start_limit > 0:
        marker = _base_figure("Selected segment", duration, height=100)
        marker.add_vrect(x0=segment.start_s, x1=segment.end_s, fillcolor="#43AE98", opacity=0.8, line_width=0)
        marker.update_yaxes(visible=False)
        st.plotly_chart(marker, theme=None, key="selection_preview", config={"displayModeBar": False})
    return content_hash, duration, segment


def _audio_url(playback: bytes) -> str:
    # Streamlit 1.45 registers WAVs here for its own audio widget. Register
    # outside the playback fragment so ticks never hash or transfer the WAV.
    url = runtime.get_instance().media_file_mgr.add(playback, "audio/wav", "setmap.playback")
    prefix = st.get_option("server.baseUrlPath").strip("/")
    return f"/{prefix}{url}" if prefix else url


@st.fragment
def _playback_dashboard(
    audio_url: str, navigation_key: str, result: AnalysisResult, *,
    prepared_roadmap: ui_components.PreparedRoadmap | None, keys: list[KeySegment],
    recognition: tuple[list[TrackObservation], list[TrackSegment]] | None,
    events: tuple[SetEvent, ...] | None, overlays: tuple[SetEvent, ...], lead_in: int,
    chapters=(), summary=None, progression=(), transition_harmony=(), music_similarity=None,
) -> None:
    duration = result.segment_end_s
    start = result.segment_start_s
    st.html(Path(__file__).with_name("setmap") / "player_frontend" / "dock.css")
    roadmap_area = st.container()
    with st.container(key="playback_width"), st.container(key="playback_dock"):
        player = render_synced_player(audio_url, result.analyzed_duration_s, key=navigation_key, start_s=start)
    selected = start + player.position_s
    selected_event = st.session_state.get(f"{navigation_key}_event")
    if player.origin == "user_seek" or (
        selected_event is not None
        and any(event.event_id == selected_event and selected >= event.end_time for event in events or ())
    ):
        clear_event_selection(navigation_key)
        selected_event = None
    with roadmap_area:
        if prepared_roadmap is not None:
            ui_components.render_details(result, selected)
        if recognition is not None:
            observations, segments = recognition
            render_recognition_timeline(observations, segments, duration, selected, timestamp_key=navigation_key, start_s=start)
        if prepared_roadmap is not None:
            ui_components.render_roadmap(
                result.windows, selected, duration_s=duration, prepared=prepared_roadmap,
                feature_windows=result.feature_windows, events=overlays, selected_event=selected_event,
                timestamp_key=navigation_key, lead_in_s=lead_in,
            )
            key_windows = result.feature_windows.get("key", result.windows)
            ui_components.render_harmony(keys, key_windows, selected, duration, navigation_key)
            if chapters:
                render_chapters(chapters, summary, start, duration, selected, navigation_key)
                with st.expander("Harmonic progression"):
                    render_harmony_progression(progression, transition_harmony,
                                               timestamp_key=navigation_key, duration_s=duration, selected_s=selected)
            if music_similarity:
                with st.expander("Explore learned musical similarity"):
                    render_similarity(music_similarity, result, selected, navigation_key)
        if events is not None:
            render_event_list(events, duration, timestamp_key=navigation_key, lead_in_s=lead_in, selected_s=selected)
        if recognition is not None:
            render_tracklist(observations, segments, duration, timestamp_key=navigation_key)


def main() -> None:
    st.set_page_config(page_title="SetMap", layout="wide")
    st.title("SetMap")
    summary_area, playback_area = st.container(), st.container()
    with st.sidebar:
        uploaded = st.file_uploader("Upload a DJ set", type=["wav", "mp3", "mp4", "mpeg4"])
        if uploaded is not None:
            try:
                content_hash, source_duration, segment = _select_segment(uploaded)
            except (DecodeError, InvalidAudioError, OSError) as exc:
                st.error(str(exc))
                return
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
        run = st.button("Analyze Selected Segment", type="primary", disabled=uploaded is None)
        compute_similarity = st.button("Compute Musical Similarity", disabled=uploaded is None)
        min_chapter = st.number_input("Minimum chapter length (seconds)", min_value=30, max_value=300, value=90, step=15)
        recognition_config, recognize, refresh = recognition_controls(uploaded is not None)
        event_config, event_types, show_event_overlays, lead_in = event_controls()

    if uploaded is None:
        for key in ("analysis", "recognition_results", "playback_preview", "event_cache", "recording_metadata",
                    "advanced_cache", "similarity_cache", "set_summary"):
            st.session_state.pop(key, None)
        reset_player()
        st.info("Upload a WAV, MP3, MP4, or MPEG4 to analyze its audio.")
        return

    config = WindowConfig(
        window_seconds=window, hop_seconds=hop, **feature_settings
    )
    model_id = ai_model.model_identity() if use_ai else None
    cache_key = analysis_cache_key(content_hash, config, model_id, segment=segment)
    analyses = st.session_state.setdefault("analysis", OrderedDict())
    current = analyses.get(cache_key)
    if current:
        analyses.move_to_end(cache_key)

    failed = current and any(record.ai_status == "error" for record in current[1].feature_windows["danceability"])
    if run and (current is None or failed):
        progress_bar = st.progress(0, text="Decoding audio")
        try:
            with tempfile.TemporaryDirectory(prefix="setmap-") as folder:
                path = _upload_path(folder, uploaded)

                def update(done: int, total: int) -> None:
                    progress_bar.progress(done / total, text=f"Analyzed {done} of {total} feature windows")

                result, playback = analyze_with_playback(
                    path, config, use_ai, progress=update, segment=segment,
                    source_duration_s=source_duration, content_hash=content_hash,
                )
            current = (cache_key, result, playback)
            analyses[cache_key] = current
            analyses.move_to_end(cache_key)
            if len(analyses) > 2:
                analyses.popitem(last=False)
        except (DecodeError, InvalidAudioError, AnalysisError, OSError) as exc:
            st.error(str(exc))
            return
        finally:
            progress_bar.empty()

    playback_key = f"{content_hash}:{config.sample_rate}:{segment}"
    segment_start = segment.start_s if segment else 0.0
    upload_id = getattr(uploaded, "file_id", "")
    navigation_key = f"setmap_player:{upload_id}:{playback_key}"
    event_cache = st.session_state.get("event_cache")
    if event_cache is not None and event_cache["playback_key"] != playback_key:
        st.session_state.pop("event_cache")
        event_cache = None

    recognition_key = (playback_key, recognition_config)
    recognized = st.session_state.get("recognition_results")
    if recognized and recognized[0] != recognition_key:
        st.session_state.pop("recognition_results")
        recognized = None
    retained = st.session_state.get("playback_preview")
    if retained and retained[0] != playback_key:
        st.session_state.pop("playback_preview")
        retained = None
    if current is not None and (retained is None or retained[2] is not current[2]):
        retained = (playback_key, current[1], current[2])
        st.session_state["playback_preview"] = retained

    if recognize and recognition_config is not None:
        progress_bar = st.progress(0, text="Preparing recognition clips")
        try:
            if current:
                _, _, recognition_playback = current
            else:
                if retained is None:
                    standalone_result, recognition_playback = _decode_for_recognition(uploaded, config, playback_key, segment, source_duration)
                    retained = (playback_key, standalone_result, recognition_playback)
                    st.session_state["playback_preview"] = retained
                else:
                    _, _, recognition_playback = retained

            def update_recognition(done: int, total: int) -> None:
                progress_bar.progress(done / max(total, 1), text=f"Checked {done} of {total} recognition clips")

            observations, segments = run_recognition(
                recognition_playback, hashlib.sha256(playback_key.encode()).hexdigest(), recognition_config, force=refresh, progress=update_recognition,
            )
            recognized = (recognition_key, observations, segments)
            st.session_state["recognition_results"] = recognized
        except (DecodeError, InvalidAudioError, OSError, RuntimeError, ValueError) as exc:
            st.error(f"Track recognition could not finish. {exc}")
        finally:
            progress_bar.empty()

    active = current or retained
    if active is None:
        reset_player()
        return

    _, result, playback = active
    result = replace(result, source_name=Path(uploaded.name).name)
    with summary_area:
        if current is not None:
            ui_components.render_header(result)
        else:
            st.subheader(result.source_name)
    initialize_player(navigation_key, result.analyzed_duration_s, start_s=segment_start)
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
            local_events = event_cache["analysis"]
            event_analysis = replace(
                local_events,
                events=tuple(_shift_event(row, segment_start) for row in local_events.events),
                candidates=tuple(_shift_event(row, segment_start) for row in local_events.candidates),
            )
            visible_events = tuple(event for event in event_analysis.events if event.type in event_types)
        except (ValueError, RuntimeError, OSError) as exc:
            st.warning(f"Set structure could not be measured. {exc}")
    track_segments = []
    observations = []
    if recognized:
        track_segments = [
            _shift_time(row, segment_start, "start_estimate", "end_estimate", "first_detection", "last_detection")
            for row in recognized[2]
        ]
        observations = [
            _shift_time(row, segment_start, "sample_timestamp", "clip_start", "clip_end")
            for row in recognized[1]
        ]
    overlays = visible_events if show_event_overlays else ()
    keys = []
    prepared_roadmap = None
    with summary_area:
        if event_analysis is not None:
            counts = Counter(event.type for event in event_analysis.events)
            for column, label, event_type in zip(
                st.columns(3), ("Candidate transitions", "Candidate breakdowns", "Candidate drops"),
                ("transition", "breakdown", "drop"), strict=True,
            ):
                column.metric(label, counts[event_type])
        if recognized:
            st.metric("Recognized track segments", sum(segment.status == "matched" for segment in track_segments))
        if current is not None:
            keys = key_segments(
                result.feature_windows.get("key", result.windows), result.segment_end_s, start_s=segment_start,
            )
            show_raw_bpm = st.checkbox("Show raw BPM")
            prepared_roadmap = ui_components.prepare_roadmap(
                result.windows, duration_s=result.segment_end_s, start_s=segment_start,
                feature_windows=result.feature_windows, show_raw_bpm=show_raw_bpm, events=overlays,
            )
    chapters, progression, transition_harmony, summary = (), (), (), None
    music_similarity = None
    if current is not None:
        complete_events = event_analysis.events if event_analysis else ()
        advanced_key = (cache_key, min_chapter, event_cache.get("event_key") if event_analysis else None,
                        tuple(track_segments))
        cached = st.session_state.get("advanced_cache")
        if cached is None or cached[0] != advanced_key:
            chapters = generate_chapters(result, complete_events, track_segments, min_duration_s=min_chapter)
            progression = analyze_harmonic_progression(keys)
            transition_harmony = analyze_transition_harmony(complete_events, keys)
            cached = (advanced_key, chapters, progression, transition_harmony)
            st.session_state["advanced_cache"] = cached
        _, chapters, progression, transition_harmony = cached
        model = os.environ.get("SETMAP_OLLAMA_MODEL")
        summary_key = summary_cache_key(result, chapters, complete_events, track_segments, model=model)
        cached_summary = st.session_state.get("set_summary")
        if cached_summary is None or cached_summary[0] != summary_key:
            with st.spinner("Summarizing set chapters"):
                summary = generate_summary(result, chapters, complete_events, track_segments, model=model)
            cached_summary = (summary_key, summary)
            st.session_state["set_summary"] = cached_summary
        summary = cached_summary[1]

        similarity_key = (playback_key, similarity.model_identity(), similarity.WINDOW_S)
        similarities = st.session_state.setdefault("similarity_cache", OrderedDict())
        if compute_similarity and similarity_key not in similarities:
            try:
                with st.spinner("Extracting pretrained music embeddings"):
                    similarities[similarity_key] = similarity.analyze_similarity(playback, segment_start)
                if len(similarities) > 3:
                    similarities.popitem(last=False)
            except (similarity.ModelUnavailable, similarity.ModelInferenceError, OSError) as exc:
                st.warning(str(exc))
        if similarity_key in similarities:
            similarities.move_to_end(similarity_key)
            music_similarity = similarities[similarity_key]
            if music_similarity is None:
                st.caption("No audible section was long enough for a music embedding.")
    elif compute_similarity:
        st.info("Analyze the selected segment before computing similarity.")
    details = advanced_collections(chapters, summary, progression, transition_harmony, music_similarity)
    audio_url = _audio_url(playback)
    with playback_area:
        _playback_dashboard(
            audio_url, navigation_key, result, prepared_roadmap=prepared_roadmap,
            keys=keys, recognition=(observations, track_segments) if recognized else None,
            events=visible_events if event_analysis is not None else None, overlays=overlays, lead_in=lead_in,
            chapters=chapters, summary=summary, progression=progression, transition_harmony=transition_harmony,
            music_similarity=music_similarity,
        )
    with st.sidebar:
        if current is not None:
            st.download_button("Download CSV", windows_csv(result), "windows.csv", "text/csv", on_click="ignore")
            st.download_button("Download feature CSV", feature_windows_csv(result), "features.csv", "text/csv", on_click="ignore")
            st.download_button(
                "Download JSON",
                analysis_json(
                    result, events=[asdict(event) for event in event_analysis.events] if event_analysis else [],
                    key_segments=[asdict(segment) for segment in keys],
                    recognized_tracks=[asdict(segment) for segment in track_segments], **details,
                ),
                "analysis.json", "application/json", on_click="ignore",
            )
            st.download_button("Download key segments CSV", keys_csv(keys), "key-segments.csv", "text/csv", on_click="ignore")
            for collection, label in (("chapters", "Chapters"), ("harmonic_progression", "Harmonic progression"),
                                      ("transition_harmony", "Transition harmony")):
                if details[collection]:
                    st.download_button(f"Download {label} CSV", rows_csv(details[collection]),
                                       f"{collection}.csv", "text/csv", on_click="ignore")
            if music_similarity:
                st.download_button("Download Similarity JSON", json.dumps(details["similarity"], allow_nan=False),
                                   "similarity.json", "application/json", on_click="ignore")
                points = [
                    {"timestamp_s": stamp, "pc1": point[0], "pc2": point[1]}
                    for stamp, point in zip(music_similarity.timestamps, music_similarity.coordinates, strict=True)
                ]
                st.download_button("Download Similarity points CSV", rows_csv(points),
                                   "similarity-points.csv", "text/csv", on_click="ignore")
        if event_analysis is not None:
            st.download_button("Download events JSON", events_json(event_analysis), "events.json", "application/json", on_click="ignore")
            st.download_button("Download events CSV", events_csv(event_analysis), "events.csv", "text/csv", on_click="ignore")
        if recognized:
            st.download_button("Download recognition JSON", recognition_json(observations, track_segments),
                               "recognition.json", "application/json", on_click="ignore")
            st.download_button("Download raw recognition CSV", recognition_csv(observations, TrackObservation),
                               "recognition-observations.csv", "text/csv", on_click="ignore")
            st.download_button("Download tracklist CSV", recognition_csv(track_segments, TrackSegment),
                               "tracklist.csv", "text/csv", on_click="ignore")


if __name__ == "__main__":
    main()
