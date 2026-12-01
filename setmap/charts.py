"""Plotly figures for the time-aligned analysis roadmap."""

import colorsys
from math import ceil

import plotly.graph_objects as go

from setmap.schema import WindowFeatures


def format_timestamp(seconds: float) -> str:
    minutes, seconds = divmod(int(seconds), 60)
    return f"{minutes}:{seconds:02d}"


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
        title={"text": title, "x": 0.01, "font": {"size": 16}},
        height=height,
        margin={"l": 52, "r": 22, "t": 42, "b": 28},
        showlegend=False,
        xaxis=_time_axis(end_s),
        yaxis={"fixedrange": True, "zeroline": False},
    )
    return figure


def _numeric_figure(
    records: list[WindowFeatures],
    end_s: float,
    field: str,
    title: str,
    color: str,
    missing_message: str,
    *,
    normalized: bool = False,
) -> go.Figure:
    values = [getattr(record, field) for record in records]
    figure = _base_figure(title, end_s)
    figure.add_trace(
        go.Scatter(
            x=[record.center_s for record in records],
            y=values,
            customdata=[format_timestamp(record.center_s) for record in records],
            mode="markers" if field == "danceability" else "lines+markers",
            connectgaps=False,
            line={"color": color, "width": 2},
            marker={"color": color, "size": 7},
            hovertemplate="%{customdata} · %{y:.2f}<extra></extra>",
        )
    )
    if normalized:
        figure.update_yaxes(range=[0, 1], dtick=0.25)
    if all(value is None for value in values):
        figure.add_annotation(
            text=missing_message,
            x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False,
        )
        if not normalized:
            figure.update_yaxes(showticklabels=False)
    return figure


def _camelot_color(code: str | None) -> str:
    if code is None:
        return "#78828B"
    hue = (int(code[:-1]) - 1) / 12
    saturation = 0.48 if code[-1] == "A" else 0.68
    red, green, blue = colorsys.hls_to_rgb(hue, 0.42, saturation)
    return f"rgb({round(255 * red)},{round(255 * green)},{round(255 * blue)})"


def _camelot_strip(records: list[WindowFeatures], end_s: float) -> go.Figure:
    left_edges, widths, labels, colors, hover = [], [], [], [], []
    for index, record in enumerate(records):
        start, end = record.start_s, record.end_s
        # Assign overlaps to the closest center, without extending beyond measured audio.
        if index:
            start = max(start, (records[index - 1].center_s + record.center_s) / 2)
        if index + 1 < len(records):
            end = min(end, (record.center_s + records[index + 1].center_s) / 2)
        left_edges.append(start)
        widths.append(end - start)
        code = record.camelot
        key = record.key or "Unknown key"
        if code is not None and 0 < index < len(records) - 1:
            previous, following = records[index - 1], records[index + 1]
            if (
                previous.camelot == following.camelot
                and previous.camelot not in (None, code)
                and previous.end_s >= record.start_s
                and following.start_s <= record.end_s
            ):
                code = None
                key = "Isolated key change"
        labels.append(code or "Unknown")
        colors.append(_camelot_color(code))
        hover.append([
            code or "Unknown",
            key,
            format_timestamp(record.start_s),
            format_timestamp(record.end_s),
        ])

    figure = _base_figure("Key · Camelot", end_s, height=130)
    figure.add_trace(
        go.Bar(
            orientation="h",
            x=widths,
            y=["Key"] * len(records),
            base=left_edges,
            width=0.78,
            marker={"color": colors},
            text=labels,
            textposition="inside",
            insidetextanchor="middle",
            insidetextfont={"color": "white"},
            customdata=hover,
            hovertemplate="%{customdata[0]} · %{customdata[1]}<br>"
                          "%{customdata[2]}–%{customdata[3]}<extra></extra>",
        )
    )
    figure.update_layout(barmode="overlay", uniformtext={"minsize": 9, "mode": "hide"})
    figure.update_yaxes(showticklabels=False, showgrid=False)
    return figure


def build_roadmap(
    records: list[WindowFeatures], *, duration_s: float | None = None
) -> dict[str, go.Figure]:
    """Return the four roadmap plots with a common horizontal scale in seconds."""
    end_s = max(max((record.end_s for record in records), default=1.0), duration_s or 0)
    return {
        "bpm": _numeric_figure(records, end_s, "bpm", "Tempo · BPM", "#4087C4",
                               "No reliable tempo estimates"),
        "energy": _numeric_figure(records, end_s, "energy", "Relative energy", "#1E927A",
                                  "No energy estimates", normalized=True),
        "camelot": _camelot_strip(records, end_s),
        "danceability": _numeric_figure(records, end_s, "danceability", "AI danceability",
                                        "#A167BC", "No model predictions", normalized=True),
    }
