"""Plotly figures for the time-aligned analysis roadmap."""

import colorsys
from math import ceil

import plotly.graph_objects as go

from setmap.camelot import key_segments
from setmap.event_schema import SetEvent
from setmap.schema import WindowFeatures


def format_timestamp(seconds: float, *, precise: bool = False) -> str:
    if precise:
        minutes, tenths = divmod(round(seconds * 10), 600)
        whole, fraction = divmod(tenths, 10)
        suffix = f".{fraction}" if fraction else ""
        return f"{minutes}:{whole:02d}{suffix}"
    minutes, whole = divmod(int(seconds), 60)
    return f"{minutes}:{whole:02d}"


def _time_axis(end_s: float) -> dict:
    step = next(
        (interval for interval in (5, 10, 15, 30, 60, 120, 300) if end_s / interval <= 8),
        600,
    )
    ticks = list(range(0, ceil(end_s), step))
    if end_s % step == 0:
        ticks.append(int(end_s))
    return {
        "range": [0, end_s],
        "tickvals": ticks,
        "ticktext": [format_timestamp(tick) for tick in ticks],
        "fixedrange": True,
        "showgrid": True,
        "zeroline": False,
    }


def _base_figure(title: str, end_s: float, height: int = 212) -> go.Figure:
    figure = go.Figure()
    figure.update_layout(
        template="plotly_dark",
        paper_bgcolor="#141923",
        plot_bgcolor="#141923",
        title={"text": title, "x": 0.01, "font": {"size": 16}},
        height=height,
        margin={"l": 52, "r": 22, "t": 46, "b": 28},
        showlegend=False,
        xaxis=_time_axis(end_s),
        yaxis={"fixedrange": True, "zeroline": False},
    )
    return figure


def _trace(
    records: list[WindowFeatures], field: str, name: str, color: str, *,
    markers_only: bool = False,
) -> go.Scatter:
    confidence_field = "bpm_confidence" if field == "bpm" else None
    return go.Scatter(
        x=[record.center_s for record in records],
        y=[getattr(record, field) for record in records],
        name=name,
        customdata=[
            [
                format_timestamp(record.center_s, precise=True),
                _confidence_text(getattr(record, confidence_field)) if confidence_field else "",
            ]
            for record in records
        ],
        mode="markers" if markers_only else "lines+markers",
        connectgaps=False,
        line={"color": color, "width": 2},
        marker={"color": color, "size": 5},
        hovertemplate="%{customdata[0]} · %{y:.2f}%{customdata[1]}<extra>%{fullData.name}</extra>",
    )


def _confidence_text(value: float | None) -> str:
    return "" if value is None else f"<br>Confidence {value:.0%}"


def _numeric_figure(
    records: list[WindowFeatures],
    end_s: float,
    field: str,
    title: str,
    name: str,
    color: str,
    missing_message: str,
    *,
    normalized: bool = False,
    markers_only: bool = False,
) -> go.Figure:
    figure = _base_figure(title, end_s)
    figure.add_trace(_trace(records, field, name, color, markers_only=markers_only))
    if normalized:
        figure.update_yaxes(range=[0, 1], dtick=0.25)
    if all(getattr(record, field) is None for record in records):
        figure.add_annotation(
            text=missing_message,
            x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False,
        )
    return figure


def _camelot_color(code: str | None) -> str:
    if code is None:
        return "#424B57"
    hue = (int(code[:-1]) - 1) / 12
    saturation = 0.48 if code[-1] == "A" else 0.68
    red, green, blue = colorsys.hls_to_rgb(hue, 0.42, saturation)
    return f"rgb({round(255 * red)},{round(255 * green)},{round(255 * blue)})"


def _camelot_strip(records: list[WindowFeatures], end_s: float) -> go.Figure:
    left_edges, widths, codes, labels, hover = [], [], [], [], []
    for segment in key_segments(records, end_s):
        start, end, code = segment.start_s, segment.end_s, segment.camelot
        key = segment.key or "Uncertain key"
        left_edges.append(start)
        widths.append(end - start)
        codes.append(code)
        labels.append(code or "")
        hover.append([
            code or "Unknown",
            key,
            format_timestamp(start, precise=True),
            format_timestamp(end, precise=True),
            _confidence_text(segment.confidence),
        ])

    figure = _base_figure("Key · Camelot", end_s, height=130)
    figure.add_trace(
        go.Bar(
            orientation="h",
            x=widths,
            y=["Key"] * len(widths),
            base=left_edges,
            width=0.78,
            marker={"color": [_camelot_color(code) for code in codes]},
            text=labels,
            textposition="inside",
            insidetextanchor="middle",
            insidetextfont={"color": "white"},
            customdata=hover,
            hovertemplate="%{customdata[0]} · %{customdata[1]}<br>"
                          "%{customdata[2]}–%{customdata[3]}%{customdata[4]}<extra></extra>",
        )
    )
    figure.update_layout(barmode="overlay", uniformtext={"minsize": 9, "mode": "hide"})
    figure.update_yaxes(showticklabels=False, showgrid=False)
    return figure


def _show_trace_legend(figure: go.Figure) -> None:
    figure.update_layout(
        showlegend=True,
        legend={"orientation": "h", "xanchor": "right", "x": 1, "y": 1.18},
    )


def build_roadmap(
    records: list[WindowFeatures], *,
    duration_s: float | None = None,
    feature_windows: dict[str, list[WindowFeatures]] | None = None,
    show_raw_bpm: bool = False,
) -> dict[str, go.Figure]:
    """Return four plots on a common scale using each feature's true observation times."""
    series = feature_windows or {}
    bpm = series.get("bpm", records)
    key = series.get("key", records)
    energy = series.get("energy", records)
    dance_windows = series.get("danceability", records)
    dance = [row for row in dance_windows if row.ai_status == "ok" and row.danceability is not None]
    last_window = max((row.end_s for rows in (bpm, key, energy, dance_windows) for row in rows), default=1.0)
    end_s = max(last_window, duration_s or 0)

    tempo_plot = _numeric_figure(
        bpm, end_s, "bpm", "Tempo · BPM", "Corrected BPM", "#58A6E7", "No reliable tempo estimates"
    )
    if show_raw_bpm and any(row.raw_bpm is not None for row in bpm):
        tempo_plot.add_trace(_trace(
            bpm, "raw_bpm", "Raw BPM", "#B6C4D2", markers_only=True
        ))
        _show_trace_legend(tempo_plot)

    energy_plot = _numeric_figure(
        energy, end_s, "energy", "Relative energy", "Measured", "#43AE98", "No energy estimates",
        normalized=True,
    )
    if any(row.smoothed_energy is not None for row in energy):
        energy_plot.add_trace(_trace(energy, "smoothed_energy", "Rolling average", "#F4C86C"))
        _show_trace_legend(energy_plot)

    return {
        "bpm": tempo_plot,
        "energy": energy_plot,
        "camelot": _camelot_strip(key, end_s),
        "danceability": _numeric_figure(
            dance, end_s, "danceability", "Danceability · MusiCNN score",
            "Measured model score", "#BC89E2", "No model predictions",
            normalized=True, markers_only=True,
        ),
    }


_EVENT_COLORS = {
    "transition": "#F4C86C", "breakdown": "#9E8AE4", "drop": "#F29A80",
    "buildup": "#58A6E7", "peak_energy": "#43AE98",
}


def overlay_events(
    figure: go.Figure, events: tuple[SetEvent, ...], selected_s: float,
    selected_event: str | None = None,
) -> None:
    for event_type, color in _EVENT_COLORS.items():
        group = [event for event in events if event.type == event_type]
        if not group:
            continue
        active = [
            event.event_id == selected_event or event.start_time <= selected_s < event.end_time
            for event in group
        ]
        for event, highlighted in zip(group, active, strict=True):
            if event_type != "drop":
                figure.add_vrect(
                    x0=event.start_time, x1=event.end_time, fillcolor=color,
                    opacity=0.27 if highlighted else 0.13, line_width=0, layer="below",
                )
            if event_type in {"transition", "drop"}:
                figure.add_vline(
                    x=event.timestamp, line_color=color,
                    line_dash="dash" if event_type == "transition" else "dot",
                    line_width=2 if highlighted else 1,
                )
        figure.add_trace(go.Scatter(
            name=event_type.replace("_", " ").capitalize(),
            ids=[event.event_id for event in group],
            x=[event.timestamp for event in group], y=[0.92] * len(group),
            mode="markers", marker={
                "color": color, "symbol": "diamond" if event_type == "drop" else "circle",
                "size": [13 if selected else 8 for selected in active],
            },
            customdata=[
                [format_timestamp(event.timestamp, precise=True), event.confidence, event.description]
                for event in group
            ],
            hovertemplate="%{customdata[0]} · Evidence %{customdata[1]:.0%}<br>%{customdata[2]}<extra>%{fullData.name}</extra>",
        ))
    if events:
        _show_trace_legend(figure)
