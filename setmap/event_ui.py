"""Event controls, navigation, and export for the Streamlit roadmap."""

import csv
import io
import json
from dataclasses import asdict

import streamlit as st

from setmap.charts import format_timestamp
from setmap.event_schema import EventAnalysis, EventConfig, SetEvent
from setmap.player import request_seek


EVENT_LABELS = {
    "transition": "Transition", "breakdown": "Breakdown", "drop": "Drop",
    "buildup": "Buildup", "peak_energy": "Peak energy",
}


def event_controls() -> tuple[EventConfig | None, list[str], bool, int]:
    with st.expander("Musical structure"):
        enabled = st.checkbox("Detect musical events", value=True)
        overlays = st.checkbox("Show event overlays", value=True, disabled=not enabled)
        types = st.multiselect(
            "Event types", ["transition", "breakdown", "drop"], default=["transition", "breakdown", "drop"],
            format_func=EVENT_LABELS.__getitem__, disabled=not enabled,
        )
        sensitivity = st.slider("Event sensitivity", 0.0, 1.0, 0.5, 0.05, disabled=not enabled)
        lead_in = st.slider("Drop playback lead-in (seconds)", 0, 10, 7, disabled=not enabled)
    return EventConfig(sensitivity=sensitivity) if enabled else None, types, overlays, lead_in


def events_json(analysis: EventAnalysis) -> str:
    return json.dumps(asdict(analysis), allow_nan=False, indent=2)


def events_csv(analysis: EventAnalysis) -> str:
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=list(SetEvent.__dataclass_fields__))
    writer.writeheader()
    for event in analysis.events:
        row = asdict(event)
        row["evidence"] = json.dumps(row["evidence"], allow_nan=False)
        writer.writerow(row)
    return output.getvalue()


def clear_event_selection(timestamp_key: str) -> None:
    st.session_state.pop(f"{timestamp_key}_event", None)


def jump_to(timestamp_key: str, seconds: float, duration_s: float, event_id: str | None = None) -> None:
    clear_event_selection(timestamp_key)
    if event_id is not None:
        st.session_state[f"{timestamp_key}_event"] = event_id
    request_seek(timestamp_key, min(duration_s, max(0.0, seconds)), absolute=True)


def seek_chart_point(
    chart_key: str, timestamp_key: str, duration_s: float,
    targets: list[list[tuple[float, str | None]]],
) -> None:
    points = st.session_state[chart_key]["selection"]["points"]
    if len(points) != 1:
        return
    curve, point = points[0].get("curve_number"), points[0].get("point_index")
    if not isinstance(curve, int) or not 0 <= curve < len(targets):
        return
    if not isinstance(point, int) or not 0 <= point < len(targets[curve]):
        return
    timestamp, event_id = targets[curve][point]
    jump_to(timestamp_key, timestamp, duration_s, event_id)


def event_playback_target(event: SetEvent, lead_in_s: int) -> float:
    if event.type == "drop":
        return max(0.0, event.timestamp - lead_in_s)
    return event.start_time


def render_event_list(events: tuple[SetEvent, ...], duration_s: float, *, timestamp_key: str, lead_in_s: int, selected_s: float) -> None:
    st.subheader("Musical events")
    if not events:
        st.caption("No candidates match the selected event types.")
        return
    st.caption("Evidence scores are heuristic. Event boundaries are approximate.")
    selected_event = st.session_state.get(f"{timestamp_key}_event")
    for event in events:
        label = EVENT_LABELS.get(event.type, event.type)
        time = format_timestamp(event.timestamp, precise=True)
        active = event.event_id == selected_event or event.start_time <= selected_s < event.end_time
        with st.expander(f"{time} · {label} · Evidence {event.confidence:.0%}", expanded=active):
            st.write(event.description)
            start = format_timestamp(event.start_time, precise=True)
            end = format_timestamp(event.end_time, precise=True)
            st.caption(f"{start}–{end} · {event.source.replace('_', ' ').capitalize()}")
            st.json(event.evidence, expanded=False)
            st.button(
                "Seek to lead-in" if event.type == "drop" and lead_in_s else "Seek to event",
                key=f"seek_{event.event_id}",
                on_click=jump_to,
                args=(timestamp_key, event_playback_target(event, lead_in_s), duration_s, event.event_id),
                disabled=duration_s <= 1,
            )
