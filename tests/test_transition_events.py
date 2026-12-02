from dataclasses import replace

import numpy as np
import pytest

from setmap.event_schema import EventConfig, StructuralFeatures
from setmap.recognition_schema import TrackObservation, TrackSegment
from setmap.track_segments import consolidate_tracks
from setmap.transition_events import detect_transition_events


def _features(duration=100, changes=(), quieter=None):
    times = np.arange(1.0, duration)
    rms = np.full(times.shape, 0.2)
    timbre = np.zeros((len(times), 10))
    timbre[:, 2] = 1
    for moment, band in changes:
        timbre[times >= moment] = np.eye(10)[band]
    if quieter is not None:
        start, end = quieter
        rms[(times >= start) & (times < end)] = 0.04
    return StructuralFeatures(times, rms, rms / 2, rms.copy(), timbre, duration)


def _hit(timestamp, identity, *, artist="Example artist", title=None):
    return TrackObservation(timestamp, timestamp, timestamp + 12, "matched", identity,
                            title or f"Track {identity}", artist)


def _miss(timestamp):
    return TrackObservation(timestamp, timestamp, timestamp + 12, "no_match")


def test_sustained_timbre_change_yields_audio_candidate_with_evidence():
    features = _features(changes=[(48, 8)])
    event, = detect_transition_events(features, EventConfig())
    assert event.type == "transition"
    assert event.source == "audio_analysis"
    assert event.timestamp == pytest.approx(48, abs=2)
    assert event.start_time < event.timestamp < event.end_time
    assert 0 < event.confidence <= 0.62
    assert event.evidence["spectral_novelty"] > event.evidence["novelty_threshold"]
    assert event.evidence["rms_balance"] == pytest.approx(1)


@pytest.mark.parametrize("features", [
    _features(),
    _features(changes=[(48, 8), (50, 2)]),
    _features(changes=[(40, 8), (62, 2)], quieter=(40, 62)),
    _features(duration=8, changes=[(4, 8)]),
])
def test_stable_brief_unbalanced_and_short_changes_do_not_become_transitions(features):
    assert detect_transition_events(features, EventConfig()) == []


def test_silence_and_very_quiet_timbre_change_do_not_become_transitions():
    features = _features(changes=[(42, 8)])
    silence = np.zeros_like(features.rms)
    assert detect_transition_events(replace(features, rms=silence), EventConfig()) == []
    assert detect_transition_events(replace(features, rms=silence + 1e-6), EventConfig()) == []


@pytest.mark.parametrize(("between", "first_b"), [([], 40), ([_miss(40)], 60)])
def test_repeated_recognition_supports_different_identities_with_or_without_unknowns(between, first_b):
    rows = [_hit(0, "a"), _hit(20, "a"), *between, _hit(first_b, "b"), _hit(first_b + 20, "b")]
    features = _features()
    segments = consolidate_tracks(rows, features.duration_s)
    event, = detect_transition_events(features, EventConfig(), segments)

    assert event.source == "recognition"
    assert event.start_time == 20
    assert event.end_time == first_b
    assert event.start_time < event.timestamp < event.end_time
    assert 0 < event.confidence <= 0.80
    assert event.evidence["previous_detections"] == event.evidence["next_detections"] == 2
    assert event.evidence["recognition_coverage"] == (
        "Includes unknown audio" if between else "Neighboring track evidence"
    )


def test_audio_peak_refines_recognition_timing_without_shrinking_uncertainty():
    features = _features(changes=[(47, 8)])
    rows = [_hit(0, "a"), _hit(20, "a"), _hit(60, "b"), _hit(80, "b")]
    event, = detect_transition_events(features, EventConfig(), consolidate_tracks(rows, features.duration_s))
    assert event.source == "recognition"
    assert event.timestamp == pytest.approx(47, abs=2)
    assert (event.start_time, event.end_time) == (20, 60)
    assert event.evidence["novelty_peak_s"] == event.timestamp


def test_singleton_requires_audio_support():
    rows = [_hit(0, "a"), _hit(20, "a"), _hit(60, "b")]
    features = _features()
    segments = consolidate_tracks(rows, features.duration_s)
    assert detect_transition_events(features, EventConfig(), segments) == []
    event, = detect_transition_events(_features(changes=[(47, 8)]), EventConfig(), segments)
    assert event.source == "recognition"


@pytest.mark.parametrize("rows", [
    [_hit(0, "a"), _hit(20, "a"), _hit(40, "a"), _hit(60, "a")],
    [_hit(0, "a"), _hit(20, "a"), _hit(40, "b"), _hit(60, "a")],
    [_miss(0), _miss(20), _miss(40)],
])
def test_repetition_isolated_conflicts_and_missing_recognition_do_not_invent_transitions(rows):
    features = _features()
    assert detect_transition_events(
        features, EventConfig(), consolidate_tracks(rows, features.duration_s)
    ) == []


def test_same_recognized_track_is_stronger_than_audio_only_novelty_inside_span():
    features = _features(changes=[(48, 8)])
    regions = consolidate_tracks([_hit(i, "a") for i in (0, 20, 40, 60, 80)], features.duration_s)
    assert detect_transition_events(features, EventConfig(), regions) == []


def test_recognition_can_supply_transitions_when_spectral_features_are_missing():
    features = replace(_features(), timbre=np.empty(0))
    rows = [_hit(0, "a"), _hit(20, "a"), _hit(40, "b"), _hit(60, "b")]
    event, = detect_transition_events(features, EventConfig(), consolidate_tracks(rows, features.duration_s))
    assert event.source == "recognition"
    assert (event.start_time, event.end_time) == (20, 40)


def test_match_status_without_track_identity_does_not_supply_evidence():
    features = _features()
    rows = [_hit(0, "a"), _hit(20, "a")]
    segments = consolidate_tracks(rows, features.duration_s)
    unidentified = TrackSegment(40, 72, "matched", first_detection=40, last_detection=60, detection_count=2)
    assert detect_transition_events(features, EventConfig(), [*segments, unidentified]) == []
