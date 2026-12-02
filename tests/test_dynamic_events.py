from dataclasses import replace

import numpy as np
import pytest

from setmap.dynamic_events import detect_dynamic_events
from setmap.event_schema import EventConfig, StructuralFeatures


def _features(rms, bass=None, onset=None, *, scale=1):
    rms = np.asarray(rms, dtype=float) * scale
    bass = rms * 0.6 if bass is None else np.asarray(bass, dtype=float) * scale
    onset = rms * 0.2 if onset is None else np.asarray(onset, dtype=float) * scale
    return StructuralFeatures(
        np.arange(len(rms)) + 0.5, rms, bass, onset, np.zeros((len(rms), 2)), float(len(rms)),
    )


def test_breakdown_and_drop_with_measured_evidence():
    rms = np.r_[np.full(20, 0.25), np.full(10, 0.08), np.full(20, 0.27)]
    bass = np.r_[np.full(20, 0.15), np.full(10, 0.02), np.full(20, 0.16)]
    onset = np.r_[np.full(20, 0.05), np.full(10, 0.012), np.full(20, 0.06)]
    breakdown, drop = detect_dynamic_events(_features(rms, bass, onset), EventConfig())

    assert breakdown.type == "breakdown"
    assert (breakdown.start_time, breakdown.end_time) == pytest.approx((20, 30), abs=1)
    assert breakdown.evidence["low_rms_reduction"] == pytest.approx(1 - 0.02 / 0.15)
    assert drop.type == "drop"
    assert drop.timestamp == pytest.approx(30, abs=1)
    assert drop.evidence["supporting_features"] == 3
    assert drop.evidence["onset_increase"] == pytest.approx(0.8)
    assert all(0.0 <= event.confidence <= 1.0 for event in (drop, breakdown))


@pytest.mark.parametrize("scale", [1, 0.02, 1e-5, 0])
def test_stable_and_very_quiet_rhythmic_recordings_have_no_events(scale):
    rms = np.tile([0.20, 0.21, 0.19, 0.20], 15)
    assert detect_dynamic_events(_features(rms, scale=scale), EventConfig()) == []


def test_quiet_recording_retains_relative_breakdown_and_drop():
    rms = np.r_[np.full(20, 0.25), np.full(10, 0.08), np.full(20, 0.27)]
    assert [event.type for event in detect_dynamic_events(_features(rms, scale=0.02), EventConfig())] == [
        "breakdown", "drop",
    ]
    assert detect_dynamic_events(_features(rms, scale=1e-5), EventConfig()) == []


def test_brief_pause_and_energetic_transient_do_not_create_events():
    rms = np.full(60, 0.25)
    rms[26:29] = 0
    rms[32:34] = 0.95  # Two overlapping windows can contain the same transient.
    assert detect_dynamic_events(_features(rms), EventConfig()) == []


def test_terminal_fade_and_short_recordings_do_not_create_events():
    assert detect_dynamic_events(_features([0.2, 0.01, 0.2]), EventConfig()) == []
    fade = np.r_[np.full(25, 0.25), np.linspace(0.25, 0, 20)]
    assert detect_dynamic_events(_features(fade), EventConfig()) == []


def test_gradual_recovery_is_not_a_drop():
    rms = np.r_[np.full(20, 0.25), np.full(12, 0.05), np.linspace(0.05, 0.25, 18), np.full(20, 0.25)]
    events = detect_dynamic_events(_features(rms), EventConfig())
    assert [event.type for event in events] == ["breakdown"]


def test_rhythm_loss_can_register_with_steady_overall_rms():
    rms = np.full(50, 0.25)
    bass = np.r_[np.full(20, 0.15), np.full(10, 0.02), np.full(20, 0.16)]
    onset = np.r_[np.full(20, 0.05), np.full(10, 0.012), np.full(20, 0.06)]
    breakdown, drop = detect_dynamic_events(_features(rms, bass, onset), EventConfig())
    assert breakdown.evidence["supporting_features"] == 2
    assert drop.evidence["supporting_features"] == 2


def test_breakdown_duration_and_drop_prominence_are_configurable():
    rms = np.r_[np.full(20, 0.20), np.full(8, 0.10), np.full(20, 0.20)]
    features = _features(rms)
    default = EventConfig()
    assert detect_dynamic_events(features, replace(default, min_breakdown_s=9)) == []
    assert [event.type for event in detect_dynamic_events(features, replace(default, drop_prominence=0.6))] == [
        "breakdown",
    ]


def test_missing_dynamic_measurements_produce_no_unsupported_events():
    features = _features(np.full(30, 0.25))
    assert not detect_dynamic_events(replace(features, onset=np.empty(0)), EventConfig())
    assert not detect_dynamic_events(replace(features, rms=np.full(30, np.nan)), EventConfig())
