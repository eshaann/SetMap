"""Optional Shazam controls and the time-aligned track roadmap."""

from functools import partial
from html import escape
from math import ceil

import plotly.graph_objects as go
import streamlit as st

from setmap.charts import _base_figure, format_timestamp
from setmap.event_ui import jump_to, seek_chart_point
from setmap.recognition_schema import RecognitionConfig, TrackObservation, TrackSegment


def recognition_controls(uploaded: bool) -> tuple[RecognitionConfig | None, bool, bool]:
    with st.expander("Track recognition"):
        if not st.checkbox("Enable automatic track identification"):
            return None, False, False
        st.caption("ShazamIO uses an external service to identify short samples from your recording.")
        interval = st.slider("Sample every (seconds)", min_value=30, max_value=60, value=45, step=5)
        refresh = st.checkbox("Refresh cached results", help="Request recognition again for every sample.")
        run = st.button("Recognize Tracks", disabled=not uploaded)
    return RecognitionConfig(interval_s=interval), run, refresh


def _label(segment: TrackSegment) -> str:
    if segment.status == "transition":
        return "Possible transition"
    if segment.status == "matched":
        return segment.title or "Recognized track"
    return "Unknown"


def _clock(seconds: float | None) -> str:
    return "—" if seconds is None else format_timestamp(seconds, precise=True)


def build_track_timeline(
    segments: list[TrackSegment], duration_s: float, selected_s: float
) -> go.Figure:
    figure = _base_figure("Track identification", duration_s, height=135)
    colors = {"matched": "#345F8D", "unknown": "#475467", "transition": "#7A5B35"}
    hover = [
        [
            escape(_label(segment)),
            escape(segment.artist or "—"),
            _clock(segment.start_estimate),
            _clock(segment.end_estimate),
            _clock(segment.first_detection),
            _clock(segment.last_detection),
            segment.detection_count,
            escape(segment.confidence or "—"),
        ]
        for segment in segments
    ]
    figure.add_trace(go.Bar(
        orientation="h",
        y=["Track"] * len(segments),
        base=[segment.start_estimate for segment in segments],
        x=[segment.end_estimate - segment.start_estimate for segment in segments],
        text=[escape(_label(segment)) for segment in segments],
        customdata=hover,
        marker={
            "color": [colors.get(segment.status, colors["unknown"]) for segment in segments],
            "pattern": {"shape": ["/" if segment.status == "transition" else "" for segment in segments]},
        },
        textposition="inside",
        insidetextanchor="middle",
        hovertemplate=(
            "%{customdata[0]} · %{customdata[1]}<br>Estimated span %{customdata[2]}–%{customdata[3]}"
            "<br>First / last detection %{customdata[4]} / %{customdata[5]}"
            "<br>%{customdata[6]} detections · Evidence %{customdata[7]}<extra></extra>"
        ),
    ))
    figure.data[0].marker.line = {
        "color": "#BCCBDC",
        "width": [2 if segment.start_estimate <= selected_s < segment.end_estimate else 0 for segment in segments],
    }
    figure.update_layout(uniformtext={"minsize": 10, "mode": "hide"})
    figure.update_yaxes(showticklabels=False, showgrid=False)
    figure.add_vline(x=selected_s, line_color="#BCCBDC", line_dash="dot", line_width=2)
    return figure


def render_recognition_timeline(
    observations: list[TrackObservation],
    segments: list[TrackSegment],
    duration_s: float,
    selected_s: float,
    *, timestamp_key: str | None = None,
) -> None:
    matched = sum(observation.status == "matched" for observation in observations)
    errors = sum(observation.status == "error" for observation in observations)
    st.caption(f"{matched} of {len(observations)} samples matched · {errors} recognition errors")
    if errors:
        st.warning("Some samples could not be checked. Run recognition again to retry failed samples.")
    chart_key = "track_timeline"
    on_select = "ignore"
    if timestamp_key and duration_s > 1:
        targets = [[
            (segment.first_detection if segment.first_detection is not None else segment.start_estimate, None)
            for segment in segments
        ]]
        on_select = partial(seek_chart_point, chart_key, timestamp_key, duration_s, targets)
    st.plotly_chart(
        build_track_timeline(segments, duration_s, selected_s), theme=None, key=chart_key,
        on_select=on_select, selection_mode="points", use_container_width=True,
        config={"displayModeBar": False, "scrollZoom": False},
    )



def render_tracklist(
    observations: list[TrackObservation],
    segments: list[TrackSegment],
    duration_s: float,
    *,
    timestamp_key: str,
) -> None:
    st.subheader("Tracklist")
    confirmed = [segment for segment in segments if segment.status == "matched"]
    if confirmed:
        for column, label in zip(st.columns([1, 3, 2, 1.5, 1.5]),
                                 ("Start ≈", "Title", "Artist", "Detections", "Evidence"), strict=True):
            column.text(label)
        for index, segment in enumerate(confirmed):
            start, track, artist, count, support = st.columns([1, 3, 2, 1.5, 1.5])
            first = segment.first_detection if segment.first_detection is not None else segment.start_estimate
            jump_second = min(max(0, ceil(duration_s) - 1), max(0, int(first)))
            start.button(
                _clock(segment.start_estimate), key=f"track_jump_{index}",
                help=f"Jump to first detection at {_clock(first)}",
                on_click=jump_to, args=(timestamp_key, jump_second, duration_s),
                disabled=duration_s <= 1,
            )
            track.text(segment.title or "Recognized track")
            artist.text(segment.artist or "—")
            count.text(str(segment.detection_count))
            support.text(segment.confidence or "—")
        st.caption("Segment starts and possible transitions are approximate. Jump buttons seek to the first matching sample.")
    else:
        st.info("No tracks identified in the sampled sections.")

    with st.expander("Show individual recognition attempts"):
        if not observations:
            st.caption("No samples were checked.")
        for observation in observations:
            status = {"matched": "Match", "no_match": "No match", "error": "Error"}[observation.status]
            clip = f"{_clock(observation.clip_start)}–{_clock(observation.clip_end)}"
            details = [observation.title, observation.artist, observation.error]
            st.text(" · ".join([clip, status, *(detail for detail in details if detail)]))


def render_recognition(
    observations: list[TrackObservation],
    segments: list[TrackSegment],
    duration_s: float,
    selected_s: float,
    *,
    timestamp_key: str,
) -> None:
    render_recognition_timeline(observations, segments, duration_s, selected_s, timestamp_key=timestamp_key)
    render_tracklist(observations, segments, duration_s, timestamp_key=timestamp_key)
