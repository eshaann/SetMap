"""Streamlit controls for inspecting a roadmap at a single timestamp."""

from collections import Counter
from functools import partial
from math import ceil
from statistics import median

import streamlit as st

from setmap.camelot import KEY_BY_CODE, KeySegment, build_wheel, harmonic_neighbors
from setmap.charts import build_roadmap, format_timestamp, overlay_events
from setmap.event_schema import SetEvent
from setmap.event_ui import clear_event_selection, event_playback_target, jump_to, seek_chart_point
from setmap.schema import AnalysisResult, WindowFeatures


_STATUS_LABELS = {
    "ok": "Predictions available",
    "unavailable": "Model unavailable",
    "error": "Inference error",
    "not_run": "Not run",
}


_TEMPO_DETAILS = {
    "context_pulse": "Pulse adjusted using neighboring windows",
    "alternate_pulse": "Alternate pulse selected",
    "smoothed": "Small fluctuation smoothed",
    "isolated_conflict": "Isolated estimate withheld",
    "insufficient": "Insufficient rhythmic evidence",
    "outside_range": "Estimate is outside the configured range",
    "weak": "Weak rhythmic evidence",
}
_KEY_DETAILS = {
    "neighbor_supported": "Supported by adjacent key estimates",
    "isolated_uncertain": "Isolated estimate withheld",
    "insufficient_harmony": "Insufficient harmonic evidence",
    "ambiguous": "Several keys fit the harmonic evidence",
}


def _feature(result: AnalysisResult, name: str) -> list[WindowFeatures]:
    return result.feature_windows.get(name, result.windows)


def render_header(result: AnalysisResult) -> None:
    st.subheader(result.source_name)
    st.caption(f"{format_timestamp(result.analyzed_duration_s)} analyzed")
    tempo = [
        row.bpm for row in _feature(result, "bpm")
        if row.bpm is not None and row.bpm_confidence is not None and row.bpm_confidence >= 0.4
    ]
    key_counts = Counter(
        row.camelot for row in _feature(result, "key")
        if row.camelot is not None and row.key_confidence is not None
        and row.key_confidence >= 0.2 and row.key_status in (None, "measured")
    ).most_common(2)
    dominant_key = "Unknown"
    if key_counts and (len(key_counts) == 1 or key_counts[0][1] > key_counts[1][1]):
        dominant_key = key_counts[0][0]
    peak = max(
        (row for row in _feature(result, "energy") if row.energy is not None and row.energy > 0),
        key=lambda row: row.energy,
        default=None,
    )
    dance = _feature(result, "danceability")
    predictions = sum(row.ai_status == "ok" and row.danceability is not None for row in dance)
    length, bpm, key, energy, windows, ai = st.columns(6)
    length.metric("Recording", format_timestamp(result.duration_s))
    bpm.metric("Median BPM", _metric(median(tempo) if tempo else None, 1))
    key.metric("Most frequent key", dominant_key)
    energy.metric("Peak energy", format_timestamp(peak.center_s, precise=True) if peak else "Unknown")
    feature_counts = ", ".join(
        f"{label} {len(result.feature_windows[name])}"
        for name, label in (("bpm", "BPM"), ("key", "key"), ("energy", "energy"), ("danceability", "AI"))
        if name in result.feature_windows
    )
    count_help = "Number of rows in the compatibility export."
    if feature_counts:
        count_help = f"{count_help} Feature window counts are {feature_counts}."
    windows.metric("Analysis windows", len(result.windows), help=count_help)
    ai.metric("Model predictions", predictions)

    statuses = {row.ai_status for row in dance}
    labels = [_STATUS_LABELS[status] for status in _STATUS_LABELS if status in statuses]
    if "ok" in statuses and "not_run" in statuses:
        labels.remove(_STATUS_LABELS["not_run"])
        labels.append("Some windows skipped")
    model = result.model_name or "Danceability AI"
    st.caption(f"{model} · {', '.join(labels) or 'Not run'}")
    for warning in result.warnings:
        st.warning(warning)


def timestamp_widget_key(result: AnalysisResult) -> str:
    last_second = max(0, ceil(result.analyzed_duration_s) - 1)
    return f"roadmap_time_{result.cache_key or result.source_name}_{last_second}"


def select_timestamp(result: AnalysisResult) -> float:
    """Select an integer second strictly inside the available playback range."""
    last_second = max(0, ceil(result.analyzed_duration_s) - 1)
    if last_second == 0:
        return 0.0
    return float(
        st.slider(
            "Timestamp in seconds",
            min_value=0,
            max_value=last_second,
            value=0,
            key=timestamp_widget_key(result),
            on_change=clear_event_selection, args=(timestamp_widget_key(result),),
        )
    )


def window_at_timestamp(
    records: list[WindowFeatures], selected_s: float
) -> WindowFeatures | None:
    """Find the closest analysis center among windows covering the timestamp."""
    covering = (window for window in records if window.start_s <= selected_s < window.end_s)
    return min(
        covering,
        key=lambda window: (abs(window.center_s - selected_s), -window.center_s),
        default=None,
    )


def render_roadmap(
    records: list[WindowFeatures], selected_s: float, *,
    duration_s: float | None = None,
    feature_windows: dict[str, list[WindowFeatures]] | None = None,
    show_raw_bpm: bool = False,
    events: tuple[SetEvent, ...] = (),
    selected_event: str | None = None,
    timestamp_key: str | None = None,
    lead_in_s: int = 7,
) -> None:
    if not records and not any((feature_windows or {}).values()):
        st.info("No analysis windows to display.")
        return
    roadmap = build_roadmap(
        records, duration_s=duration_s, feature_windows=feature_windows, show_raw_bpm=show_raw_bpm
    )
    event_targets = {event.event_id: event_playback_target(event, lead_in_s) for event in events}
    for name, figure in roadmap.items():
        if name == "energy":
            overlay_events(figure, events, selected_s, selected_event)
        figure.add_vline(x=selected_s, line_color="#BCCBDC", line_dash="dot", line_width=2)
        chart_key = f"roadmap_{name}"
        on_select = "ignore"
        if timestamp_key and duration_s and duration_s > 1:
            targets = []
            for trace in figure.data:
                if trace.type == "bar":
                    targets.append([(ceil(start), None) for start in trace.base])
                elif trace.ids is not None:
                    targets.append([(event_targets[event_id], event_id) for event_id in trace.ids])
                else:
                    targets.append([(time, None) for time in trace.x])
            on_select = partial(seek_chart_point, chart_key, timestamp_key, duration_s, targets)
        st.plotly_chart(
            figure,
            theme=None,
            use_container_width=True,
            config={"displayModeBar": False, "scrollZoom": False},
            key=chart_key, on_select=on_select, selection_mode="points",
        )


def _metric(value: float | None, decimals: int = 0) -> str:
    return "Unknown" if value is None else f"{value:.{decimals}f}"


def _confidence(value: float | None) -> str:
    return "Confidence unavailable" if value is None else f"Confidence {value:.0%}"


def _window_span(window: WindowFeatures) -> str:
    start = format_timestamp(window.start_s, precise=True)
    end = format_timestamp(window.end_s, precise=True)
    return f"{start}–{end}"


def render_details(result: AnalysisResult, selected_s: float) -> None:
    st.subheader(f"At {format_timestamp(selected_s)}")
    tempo, harmony, loudness, dance = (
        window_at_timestamp(_feature(result, name), selected_s)
        for name in ("bpm", "key", "energy", "danceability")
    )
    bpm, key, energy, ai = st.columns(4)

    bpm.metric("Tempo · BPM", _metric(tempo.bpm if tempo else None, 1))
    if tempo:
        bpm.caption(f"{_window_span(tempo)} · {_confidence(tempo.bpm_confidence)}")
        label = _TEMPO_DETAILS.get(tempo.bpm_status)
        if label:
            bpm.caption(label)
        if tempo.raw_bpm is not None:
            bpm.caption(f"Raw estimate {_metric(tempo.raw_bpm, 1)} BPM")

    key.metric("Camelot", harmony.camelot if harmony and harmony.camelot else "Unknown")
    if harmony:
        key.caption(" · ".join(filter(None, [
            harmony.key, _window_span(harmony), _confidence(harmony.key_confidence),
        ])))
        label = _KEY_DETAILS.get(harmony.key_status)
        if label:
            key.caption(label)
        if harmony.raw_key:
            key.caption(" · ".join(filter(None, [
                f"Raw estimate {harmony.raw_key}", harmony.raw_camelot,
            ])))

    energy.metric("Relative energy", _metric(loudness.energy if loudness else None, 2))
    if loudness:
        energy.caption(_window_span(loudness))
        if loudness.smoothed_energy is not None:
            energy.caption(f"Rolling average {_metric(loudness.smoothed_energy, 2)}")

    score = dance.danceability if dance and dance.ai_status == "ok" else None
    ai.metric("Danceability score", _metric(score, 2))
    if score is not None:
        center = format_timestamp(dance.center_s, precise=True)
        ai.caption(f"MusiCNN · center {center} · {_window_span(dance)}")
    elif dance:
        ai.caption(_STATUS_LABELS[dance.ai_status])
    else:
        ai.caption("No model window covers this time")


def render_playback(audio_wav: bytes, selected_s: float) -> None:
    st.audio(audio_wav, format="audio/wav", start_time=int(selected_s))


def render_harmony(
    segments: list[KeySegment], records: list[WindowFeatures], selected_s: float,
    duration_s: float, timestamp_key: str,
) -> None:
    st.subheader("Camelot wheel")
    current = next((row for row in segments if row.start_s <= selected_s < row.end_s), None)
    code = current.camelot if current else None
    wheel, navigation = st.columns(2)
    inspected = navigation.selectbox(
        "Find a key", [None, *KEY_BY_CODE],
        format_func=lambda value: "All keys" if value is None else f"{value} · {KEY_BY_CODE[value]}",
    )
    wheel.plotly_chart(build_wheel(code, inspected), theme=None, key="camelot_wheel",
                       config={"displayModeBar": False})
    if code:
        navigation.write(f"Current key · {code} · {current.key}")
        navigation.caption(_confidence(current.confidence))
    else:
        navigation.write("Current key · Unknown or uncertain")
    if inspected:
        navigation.caption(
            f"Conventional harmonic-mixing neighbors for {inspected} · {', '.join(harmonic_neighbors(inspected))}"
        )
    matches = [row for row in segments if inspected is None or row.camelot == inspected]
    if matches:
        options = {
            f"{format_timestamp(row.start_s, precise=True)}–{format_timestamp(row.end_s, precise=True)}"
            f" · {row.camelot or 'Unknown'}": row
            for row in matches
        }
        segment = options.get(navigation.selectbox("Key segment", options, index=None))
        navigation.button(
            "Seek to key segment", disabled=segment is None or duration_s <= 1,
            on_click=jump_to, args=(timestamp_key, ceil(segment.start_s) if segment else 0, duration_s),
        )
    else:
        navigation.caption("No segments for this key.")
    with st.expander("Raw key predictions"):
        if records:
            st.text("\n".join(
                f"{_window_span(row)} · {row.raw_camelot or '—'} · {row.raw_key or 'Unknown'}"
                f" · {_confidence(row.key_confidence)} · {row.key_status or '—'}"
                for row in records
            ))
        else:
            st.caption("No key windows were measured.")
