"""Combine explainable event candidates without changing the audio analysis pipeline."""

from dataclasses import replace
from math import isfinite
from collections.abc import Sequence

from setmap.dynamic_events import detect_dynamic_events
from setmap.event_schema import EventAnalysis, EventConfig, SetEvent, StructuralFeatures
from setmap.recognition_schema import TrackSegment
from setmap.transition_events import detect_transition_events


def _valid(event: SetEvent, duration: float) -> bool:
    return (
        all(isfinite(value) for value in (event.timestamp, event.start_time, event.end_time, event.confidence))
        and 0 <= event.start_time <= event.timestamp <= event.end_time <= duration
        and 0 <= event.confidence <= 1
    )


def _duplicate(first: SetEvent, second: SetEvent, config: EventConfig) -> bool:
    if first.type != second.type:
        return False
    if first.type == "transition" and first.source != second.source:
        recognized, acoustic = (first, second) if first.source == "recognition" else (second, first)
        return recognized.start_time <= acoustic.timestamp <= recognized.end_time
    if first.type == "breakdown":
        return max(first.start_time, second.start_time) < min(first.end_time, second.end_time)
    separation = config.event_separation_s
    if first.type == "drop":
        separation = max(separation, config.drop_cooldown_s)
    return abs(first.timestamp - second.timestamp) < separation or first.timestamp == second.timestamp


def consolidate_events(
    candidates: Sequence[SetEvent], duration: float, config: EventConfig,
) -> EventAnalysis:
    valid = sorted(
        (event for event in candidates if _valid(event, duration)),
        key=lambda event: (event.timestamp, event.type),
    )
    raw = tuple(replace(event, event_id=f"candidate_{index:03d}") for index, event in enumerate(valid, 1))
    ranked = sorted(raw, key=lambda event: (event.source != "recognition", -event.confidence, event.timestamp))
    kept: list[SetEvent] = []
    for event in ranked:
        duplicates = [prior for prior in kept if _duplicate(event, prior, config)]
        if not duplicates:
            kept.append(event)
        elif event.type == "breakdown":
            # Retain the strongest measurement while preserving the full quiet
            # interval, including when one candidate bridges two partial spans.
            start = min(event.start_time, *(prior.start_time for prior in duplicates))
            end = max(event.end_time, *(prior.end_time for prior in duplicates))
            strongest = duplicates[0]
            merged = replace(
                strongest, timestamp=start, start_time=start, end_time=end,
                evidence={**strongest.evidence, "duration_s": end - start},
            )
            kept = [merged if prior is strongest else prior for prior in kept if prior is strongest or prior not in duplicates]
    kept.sort(key=lambda event: (event.timestamp, event.type))
    return EventAnalysis(raw, tuple(
        replace(event, event_id=f"event_{index:03d}") for index, event in enumerate(kept, 1)
    ))


def analyze_events(
    features: StructuralFeatures, config: EventConfig, segments: Sequence[TrackSegment] = (),
) -> EventAnalysis:
    if not 0 <= config.sensitivity <= 1:
        raise ValueError("Sensitivity must be between 0 and 1.")
    if not all(isfinite(value) and value > 0 for value in (
        config.min_breakdown_s, config.drop_prominence, config.drop_cooldown_s, config.event_separation_s,
    )):
        raise ValueError("Event duration and threshold settings must be positive and finite.")
    dynamics = detect_dynamic_events(features, config)
    transitions = detect_transition_events(features, config, segments, retain_overlapping_audio=True)
    return consolidate_events(dynamics + transitions, features.duration_s, config)
