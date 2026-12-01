"""Streamlit controls for inspecting a roadmap at a single timestamp."""

from math import ceil

import streamlit as st

from setmap.charts import build_roadmap, format_timestamp
from setmap.schema import AnalysisResult, WindowFeatures


_STATUS_LABELS = {
    "ok": "Predictions available",
    "unavailable": "Model unavailable",
    "error": "Inference error",
    "not_run": "Not run",
}


def render_header(result: AnalysisResult) -> None:
    st.subheader(result.source_name)
    duration = format_timestamp(result.analyzed_duration_s)
    source_duration = format_timestamp(result.duration_s)
    st.caption(f"{duration} analyzed of {source_duration} · {len(result.windows)} windows")
    statuses = {window.ai_status for window in result.windows}
    labels = [_STATUS_LABELS[status] for status in _STATUS_LABELS if status in statuses]
    if "ok" in statuses and "not_run" in statuses:
        labels.remove(_STATUS_LABELS["not_run"])
        labels.append("Some windows skipped")
    model = result.model_name or "Danceability AI"
    st.caption(f"{model} · {', '.join(labels) or 'Not run'}")
    for warning in result.warnings:
        st.warning(warning)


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
            key=f"roadmap_time_{result.cache_key or result.source_name}_{last_second}",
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
    records: list[WindowFeatures], selected_s: float, *, duration_s: float | None = None
) -> None:
    if not records:
        st.info("No analysis windows to display.")
        return
    for name, figure in build_roadmap(records, duration_s=duration_s).items():
        figure.add_vline(x=selected_s, line_color="#758390", line_dash="dot", line_width=2)
        st.plotly_chart(
            figure,
            use_container_width=True,
            config={"displayModeBar": False, "scrollZoom": False},
            key=f"roadmap_{name}",
        )


def _metric(value: float | None, decimals: int = 0) -> str:
    return "Unknown" if value is None else f"{value:.{decimals}f}"


def _confidence(value: float | None) -> str:
    return "Confidence unavailable" if value is None else f"Confidence {value:.0%}"


def render_details(result: AnalysisResult, selected_s: float) -> None:
    st.subheader(f"At {format_timestamp(selected_s)}")
    window = window_at_timestamp(result.windows, selected_s)
    if window is None:
        st.info("This timestamp falls outside the analysis windows.")
        return

    bpm, key, energy, ai = st.columns(4)
    bpm.metric("Tempo · BPM", _metric(window.bpm, 1))
    bpm.caption(_confidence(window.bpm_confidence))
    key.metric("Camelot", window.camelot or "Unknown")
    key.caption(" · ".join(filter(None, [window.key, _confidence(window.key_confidence)])))
    energy.metric("Relative energy", _metric(window.energy, 2))
    energy.caption("Scaled within this recording")
    ai.metric("AI danceability", _metric(window.danceability, 2))
    ai.caption(_STATUS_LABELS[window.ai_status] if window.ai_status != "ok"
               else "Pretrained classifier score")
    st.caption(f"Analysis window {format_timestamp(window.start_s)}–{format_timestamp(window.end_s)}")


def render_playback(audio_wav: bytes, selected_s: float) -> None:
    st.audio(audio_wav, format="audio/wav", start_time=int(selected_s))
