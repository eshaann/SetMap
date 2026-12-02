"""Harmonic relationships between sustained, confidence-filtered Camelot regions."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import isclose, isfinite

from setmap.camelot import KEY_BY_CODE, KeySegment, harmonic_neighbors
from setmap.event_schema import SetEvent

MIN_KEY_CONFIDENCE = 0.20
MIN_STABLE_REGION_S = 20.0

_LABELS = {
    "same_key": ("Same key", "green"),
    "adjacent": ("Adjacent Camelot number", "blue"),
    "relative": ("Relative major/minor", "violet"),
    "other": ("Other harmonic movement", "orange"),
    "unknown": ("Insufficient evidence", "gray"),
}


@dataclass(frozen=True)
class HarmonicChange:
    timestamp: float
    start_time: float
    end_time: float
    previous_camelot: str | None
    next_camelot: str | None
    previous_key: str | None
    next_key: str | None
    relationship: str
    confidence: float | None
    evidence: dict[str, float | str]
    transition_id: str | None = None


def classify_camelot_relationship(previous: str | None, following: str | None) -> str:
    """Apply conventional same-key, adjacent-number, and relative-key rules."""
    if previous not in KEY_BY_CODE or following not in KEY_BY_CODE:
        return "unknown"
    if previous == following:
        return "same_key"
    lower, upper, relative = harmonic_neighbors(previous)
    if following in (lower, upper):
        return "adjacent"
    return "relative" if following == relative else "other"


def _ordered_regions(segments: Sequence[KeySegment]) -> list[KeySegment]:
    return sorted(
        (row for row in segments if isfinite(row.start_s) and isfinite(row.end_s) and row.end_s > row.start_s),
        key=lambda row: row.start_s,
    )


def _side(
    region: KeySegment | None, support_s: float, min_confidence: float, min_region_s: float,
) -> tuple[str | None, float | None, str]:
    if region is None or region.camelot not in KEY_BY_CODE:
        return None, None, "Key unavailable"
    confidence = region.confidence
    if confidence is None or not isfinite(confidence) or not min_confidence <= confidence <= 1:
        return None, None, "Low key confidence"
    if support_s < min_region_s:
        return None, None, "Key region too short"
    return region.camelot, confidence, "Sustained key evidence"


def _compare(
    previous: KeySegment | None, following: KeySegment | None, *,
    timestamp: float, start_time: float, end_time: float,
    previous_support: float, next_support: float, min_confidence: float, min_region_s: float,
    contiguous: bool = True, event: SetEvent | None = None,
) -> HarmonicChange:
    left, left_confidence, left_status = _side(previous, previous_support, min_confidence, min_region_s)
    right, right_confidence, right_status = _side(following, next_support, min_confidence, min_region_s)
    relationship = classify_camelot_relationship(left, right) if contiguous else "unknown"
    confidence = None
    if relationship != "unknown" and left_confidence is not None and right_confidence is not None:
        confidence = min(left_confidence, right_confidence)
    evidence = {
        "previous": left_status,
        "next": right_status,
        "previous_support_s": previous_support,
        "next_support_s": next_support,
    }
    if not contiguous:
        evidence["boundary"] = "No continuous key evidence at the boundary"
    if event:
        evidence["transition_source"] = event.source
        evidence["transition_confidence"] = event.confidence
    return HarmonicChange(
        timestamp, start_time, end_time, left, right, KEY_BY_CODE.get(left), KEY_BY_CODE.get(right),
        relationship, confidence, evidence, (event.event_id or None) if event else None,
    )


def analyze_harmonic_progression(
    segments: Sequence[KeySegment], *, min_confidence: float = MIN_KEY_CONFIDENCE,
    min_region_s: float = MIN_STABLE_REGION_S,
) -> list[HarmonicChange]:
    """Compare neighboring regions while retaining a break in evidence across gaps."""
    regions = _ordered_regions(segments)
    changes = []
    for previous, following in zip(regions, regions[1:]):
        if previous.camelot is None and following.camelot is None:
            continue
        start, end = sorted((previous.end_s, following.start_s))
        changes.append(_compare(
            previous, following, timestamp=following.start_s, start_time=start, end_time=end,
            previous_support=previous.end_s - previous.start_s, next_support=following.end_s - following.start_s,
            min_confidence=min_confidence, min_region_s=min_region_s,
            contiguous=isclose(start, end, rel_tol=0.0, abs_tol=1e-6),
        ))
    return changes


def analyze_transition_harmony(
    transitions: Sequence[SetEvent], segments: Sequence[KeySegment], *,
    min_confidence: float = MIN_KEY_CONFIDENCE, min_region_s: float = MIN_STABLE_REGION_S,
) -> list[HarmonicChange]:
    """Compare independent evidence outside each recognition-supported interval."""
    regions = _ordered_regions(segments)
    changes = []
    for event in sorted(transitions, key=lambda item: item.timestamp):
        if event.type != "transition" or event.source != "recognition":
            continue
        if not all(isfinite(value) for value in (event.start_time, event.timestamp, event.end_time)):
            continue
        if not event.start_time <= event.timestamp <= event.end_time:
            continue
        previous = next((row for row in reversed(regions) if row.start_s < event.start_time <= row.end_s), None)
        following = next((row for row in regions if row.start_s <= event.end_time < row.end_s), None)
        changes.append(_compare(
            previous, following, timestamp=event.timestamp, start_time=event.start_time, end_time=event.end_time,
            previous_support=event.start_time - previous.start_s if previous else 0.0,
            next_support=following.end_s - event.end_time if following else 0.0,
            min_confidence=min_confidence, min_region_s=min_region_s, event=event,
        ))
    return changes


def render_harmony_progression(
    progression: Sequence[HarmonicChange], transitions: Sequence[HarmonicChange], *,
    timestamp_key: str, duration_s: float, selected_s: float | None = None,
) -> None:
    """Offer a chronological list of harmonic changes and seek the selected boundary."""
    import streamlit as st

    from setmap.charts import format_timestamp
    from setmap.event_ui import jump_to

    st.subheader("Harmonic progression")
    st.caption("Camelot relationships describe mixing conventions. Keys are estimated from regions of the recording.")
    if not progression and not transitions:
        st.caption("No comparable key boundaries in this segment.")
        return

    rows = sorted([(item, False) for item in progression] + [(item, True) for item in transitions],
                  key=lambda item: item[0].timestamp)
    if selected_s is not None:
        active = next((item for item, _ in reversed(rows) if item.timestamp <= selected_s), None)
        if active is not None:
            label, color = _LABELS[active.relationship]
            st.markdown(f":{color}[{label}] at {format_timestamp(active.timestamp, precise=True)}")

    def option(index: int) -> str:
        item, recognized = rows[index]
        source = "Recognition-supported candidate" if recognized else "Key region"
        previous, following = item.previous_camelot or "Unknown", item.next_camelot or "Unknown"
        return (
            f"{format_timestamp(item.timestamp, precise=True)} · {previous} → {following}"
            f" · {_LABELS[item.relationship][0]} · {source}"
        )

    index = st.selectbox("Harmonic changes", range(len(rows)), format_func=option, key=f"{timestamp_key}_harmony_change")
    selected, recognized = rows[index]
    label, color = _LABELS[selected.relationship]
    start = format_timestamp(selected.start_time, precise=True)
    end = format_timestamp(selected.end_time, precise=True)
    st.markdown(f":{color}[{label}] · {start}–{end}")
    st.caption(
        f"{selected.previous_key or selected.evidence['previous']} → "
        f"{selected.next_key or selected.evidence['next']}"
    )
    if recognized:
        st.caption("A fingerprint-supported candidate brackets this comparison.")
    if selected.confidence is not None:
        st.caption(f"Weaker-region key confidence {selected.confidence:.0%}")
    st.button(
        f"Seek to {format_timestamp(selected.timestamp, precise=True)}",
        on_click=jump_to, args=(timestamp_key, selected.timestamp, duration_s),
        key=f"{timestamp_key}_harmony_seek",
    )
