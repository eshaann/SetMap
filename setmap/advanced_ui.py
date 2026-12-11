"""Navigation and exports for higher-level set analysis."""

import csv
import io
import json
from bisect import bisect_left
from dataclasses import asdict

import plotly.graph_objects as go
import streamlit as st

from setmap.charts import _base_figure, format_timestamp
from setmap.event_ui import jump_to, seek_chart_point
from setmap.similarity import WINDOW_S, Similarity
from setmap.ui_components import window_at_timestamp


def rows_csv(rows: list[dict]) -> str:
    if not rows:
        return ""
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows({
        key: json.dumps(value, allow_nan=False) if isinstance(value, (dict, list, tuple)) else value
        for key, value in row.items()
    } for row in rows)
    return output.getvalue()


def render_chapters(chapters, summary, start_s, end_s, selected, key):
    st.subheader("Set chapters")
    if summary:
        label = f"Local AI · {summary.model}" if summary.source == "ollama" else "Rule-based summary (no LLM)"
        st.caption(label)
        st.write(summary.text)
        if summary.warning:
            st.caption(summary.warning)
    if not chapters:
        return
    chart_key = "chapter_timeline"
    fig = _base_figure("Chapter timeline", end_s, height=136, start_s=start_s)
    fig.add_trace(go.Bar(
        orientation="h", y=["Chapter"] * len(chapters), base=[row.start_time for row in chapters],
        x=[row.end_time - row.start_time for row in chapters],
        marker_color=["#459C88" if row.start_time <= selected < row.end_time else "#3B6382" for row in chapters],
        text=[row.label for row in chapters],
        customdata=[[format_timestamp(row.start_time, precise=True), row.description] for row in chapters],
        hovertemplate="%{customdata[0]} · %{text}<br>%{customdata[1]}<extra></extra>",
    ))
    fig.update_yaxes(showticklabels=False)
    fig.add_vline(x=selected, line_color="#dce4f0", line_dash="dot")
    targets = [[(row.start_time, None) for row in chapters]]
    st.plotly_chart(
        fig, theme=None, key=chart_key, selection_mode="points", config={"displayModeBar": False},
        on_select=lambda: seek_chart_point(chart_key, key, end_s, targets),
    )
    with st.expander("Chapter details"):
        for row in chapters:
            col, detail = st.columns([1, 5])
            col.button(format_timestamp(row.start_time, precise=True), key=f"chapter_seek_{row.chapter_id}",
                       on_click=jump_to, args=(key, row.start_time, end_s))
            detail.markdown(f"**{row.label}** · through {format_timestamp(row.end_time, precise=True)}")
            detail.write(row.description)


def _observations(result, time_s):
    values = []
    for feature, field, label in (
        ("bpm", "bpm", "BPM"), ("key", "camelot", "Camelot"),
        ("energy", "energy", "Energy"), ("danceability", "danceability", "Danceability"),
    ):
        window = window_at_timestamp(result.feature_windows.get(feature, result.windows), time_s)
        value = getattr(window, field) if window else None
        if value is not None and (field != "danceability" or window.ai_status == "ok"):
            values.append(f"{label} {value:.2f}" if isinstance(value, float) else f"{label} {value}")
    return " · ".join(values) or "No covering feature estimate"


def render_similarity(similarity: Similarity, result, selected, key):
    st.subheader("Musical similarity")
    st.caption(
        f"{similarity.model} · Each point represents up to {WINDOW_S:g} seconds of audio. "
        "Nearby points have similar learned audio characteristics. "
        "PC1 and PC2 are mathematical dimensions derived from PCA, separate from BPM, energy, and musical key. "
        "The projection is fitted to this analyzed segment."
    )
    times = similarity.timestamps
    index = min(bisect_left(times, selected), len(times) - 1)
    if index and selected - times[index - 1] < times[index] - selected:
        index -= 1
    x, y = zip(*similarity.coordinates)
    labels = [format_timestamp(time, precise=True) for time in times]
    fig = go.Figure(go.Scatter(
        x=x, y=y, mode="lines+markers", line={"color": "#6e89a6", "width": 1},
        marker={
            "color": list(times), "colorscale": "Viridis",
            "size": [15 if i == index else 8 for i in range(len(times))],
            "line": {"color": "#e9edf3", "width": [2 if i == index else 0 for i in range(len(times))]},
            "showscale": len(times) > 1,
            "colorbar": {"title": "Recording", "tickvals": [times[0], times[-1]], "ticktext": [labels[0], labels[-1]]},
        },
        customdata=[[label, _observations(result, time)] for label, time in zip(labels, times, strict=True)],
        hovertemplate="%{customdata[0]}<br>%{customdata[1]}<extra></extra>",
    ))
    fig.update_layout(template="plotly_dark", xaxis_title="PC 1", yaxis_title="PC 2", height=380)
    chart_key = "similarity_map"
    targets = [[(time, None) for time in times]]
    st.plotly_chart(
        fig, theme=None, key=chart_key, selection_mode="points",
        on_select=lambda: seek_chart_point(chart_key, key, result.segment_end_s, targets),
    )
    time = st.selectbox("Similarity section", times, format_func=lambda value: format_timestamp(value, precise=True))
    st.button("Seek to similarity section", on_click=jump_to, args=(key, time, result.segment_end_s))
    if not st.checkbox("Self-similarity matrix"):
        return
    heat = go.Figure(go.Heatmap(
        x=labels, y=labels, z=similarity.cosine, zmin=-1, zmax=1, colorscale="RdBu",
        colorbar={"title": "Cosine similarity"},
        hovertemplate="Recording %{x} and %{y}<br>Cosine similarity %{z:.3f}<extra></extra>",
    ))
    heat.update_layout(template="plotly_dark", height=460, xaxis_title="Recording time", yaxis_title="Recording time")
    heat.update_yaxes(autorange="reversed")
    for axis in (heat.update_xaxes, heat.update_yaxes):
        axis(tickvals=labels[::max(1, (len(labels) + 7) // 8)])
    st.plotly_chart(heat, theme=None, key="self_similarity")


def advanced_collections(chapters, summary, progression, transitions, similarity):
    return {
        "chapters": [asdict(row) for row in chapters],
        "summary": asdict(summary) if summary else None,
        "harmonic_progression": [asdict(row) for row in progression],
        "transition_harmony": [asdict(row) for row in transitions],
        "similarity": asdict(similarity) if similarity else None,
    }
