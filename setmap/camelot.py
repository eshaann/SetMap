"""Consolidated key spans and the two-ring Camelot wheel."""

import csv
import io
from dataclasses import asdict, dataclass
from statistics import median

import plotly.graph_objects as go

from setmap.features import CAMELOT_MAP
from setmap.schema import WindowFeatures


KEY_BY_CODE = {code: key for key, code in CAMELOT_MAP.items()}


@dataclass(frozen=True)
class KeySegment:
    start_s: float
    end_s: float
    camelot: str | None
    key: str | None
    confidence: float | None


def key_segments(records: list[WindowFeatures], duration_s: float, *, start_s: float = 0.0) -> list[KeySegment]:
    """Group neighboring display cells while preserving unmeasured gaps."""
    cells = []
    starts = {}
    ends = {}
    rows = sorted(records, key=lambda row: (row.center_s, row.start_s))
    for index, row in enumerate(rows):
        start, end = max(start_s, row.start_s), min(duration_s, row.end_s)
        if start < end:
            starts.setdefault(start, []).append(index)
            ends.setdefault(end, []).append(index)

    def append(start, end, code, estimate=None):
        if end <= start:
            return
        if cells and cells[-1][1] == start and cells[-1][2] == code:
            prior_start, _, _, estimates = cells.pop()
        else:
            prior_start, estimates = start, {}
        if estimate is not None:
            index, confidence = estimate
            if confidence is not None:
                estimates[index] = confidence
        cells.append((prior_start, end, code, estimates))

    active = set()
    boundaries = sorted({start_s, duration_s, *starts, *ends})
    for start, end in zip(boundaries, boundaries[1:]):
        active.difference_update(ends.get(start, ()))
        active.update(starts.get(start, ()))
        if not active:
            append(start, end, None)
            continue
        covering = sorted(active)
        edges = [start]
        for left, right in zip(covering, covering[1:]):
            midpoint = (rows[left].center_s + rows[right].center_s) / 2
            edges.append(min(end, max(start, midpoint)))
        edges.append(end)
        for index, left, right in zip(covering, edges[:-1], edges[1:], strict=True):
            row = rows[index]
            code = row.camelot if row.camelot in KEY_BY_CODE else None
            append(left, right, code, (index, row.key_confidence) if code else None)
    return [
        KeySegment(start, end, code, KEY_BY_CODE.get(code), median(scores.values()) if scores else None)
        for start, end, code, scores in cells
    ]


def keys_csv(segments: list[KeySegment]) -> str:
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=list(KeySegment.__dataclass_fields__))
    writer.writeheader()
    writer.writerows(asdict(segment) for segment in segments)
    return output.getvalue()


def harmonic_neighbors(code: str) -> tuple[str, str, str]:
    number, ring = int(code[:-1]), code[-1]
    return (
        f"{(number - 2) % 12 + 1}{ring}", f"{number % 12 + 1}{ring}",
        f"{number}{'B' if ring == 'A' else 'A'}",
    )


def build_wheel(selected_code: str | None, inspected_code: str | None = None) -> go.Figure:
    """Render minor sectors on the inner ring and major sectors on the outer ring."""
    figure = go.Figure()
    neighbors = harmonic_neighbors(inspected_code) if inspected_code else ()
    angles = list(range(0, 360, 30))
    for suffix, inner, background in (("A", 0.32, "#35536B"), ("B", 0.65, "#4F486D")):
        codes = [f"{number}{suffix}" for number in range(1, 13)]
        figure.add_trace(go.Barpolar(
            theta=angles, r=[0.32] * 12, base=[inner] * 12, width=[29] * 12,
            marker_color=[
                "#237D69" if code == selected_code else
                "#345F8D" if code == inspected_code else
                "#706044" if code in neighbors else background
                for code in codes
            ],
            customdata=[[code, KEY_BY_CODE[code]] for code in codes],
            hovertemplate="%{customdata[0]} · %{customdata[1]}<extra></extra>",
        ))
        figure.add_trace(go.Scatterpolar(
            theta=angles, r=[inner + 0.16] * 12, text=codes, mode="text",
            textfont={"color": "#FFFFFF", "size": 13}, hoverinfo="skip",
        ))
    figure.update_layout(
        template="plotly_dark", paper_bgcolor="#141923", showlegend=False,
        height=350, margin={"l": 12, "r": 12, "t": 12, "b": 12},
        polar={
            "bgcolor": "#141923",
            "radialaxis": {"visible": False, "range": [0, 1]},
            "angularaxis": {"visible": False, "rotation": 90, "direction": "clockwise"},
        },
        annotations=[{"text": selected_code or "Unknown", "x": 0.5, "y": 0.5, "showarrow": False}],
    )
    return figure
