"""Exercise the event pipeline using decoded PCM and recognition evidence."""

import io
from dataclasses import replace

import numpy as np
import soundfile as sf

from setmap.event_schema import EventConfig, SetEvent
from setmap.events import analyze_events, consolidate_events
from setmap.recognition_schema import TrackSegment
from setmap.structural_features import extract_structural_features


def _signal(duration=104, *, gradual=False):
    sr = 22050
    t = np.arange(sr * duration) / sr
    phase = t % 0.5
    rhythm = (
        0.35 * np.sin(2 * np.pi * 65 * t) * np.exp(-13 * phase)
        + 0.08 * np.sin(2 * np.pi * 390 * t) * np.exp(-19 * phase)
    )
    tone = np.where(t < 74, np.sin(2 * np.pi * 330 * t), np.sin(2 * np.pi * 2450 * t))
    recovery = np.clip((t - 45) / 18, 0, 1) if gradual else (t >= 45)
    gain = np.where(t < 29, 1, recovery)
    audio = (1 - gain) * 0.025 * np.sin(2 * np.pi * 330 * t) + gain * (rhythm + 0.13 * tone)
    out = io.BytesIO()
    sf.write(out, audio, sr, format="WAV")
    return out.getvalue()


def test_events_locate_structural_changes_in_decoded_audio():
    features = extract_structural_features(_signal())
    analysis = analyze_events(features, EventConfig())
    drops = [event for event in analysis.events if event.type == "drop"]
    breakdowns = [event for event in analysis.events if event.type == "breakdown"]
    assert len(drops) == len(breakdowns) == 1
    assert abs(drops[0].timestamp - 45) <= 3
    assert abs(breakdowns[0].start_time - 29) <= 4
    assert abs(breakdowns[0].end_time - 45) <= 4
    assert drops[0].evidence and breakdowns[0].evidence
    assert all(0 <= event.confidence <= 1 for event in analysis.events)
    assert any(
        event.type == "transition" and abs(event.timestamp - 74) <= 5 for event in analysis.events
    )


def test_recognition_evidence_merges_with_overlapping_audio_candidate():
    features = extract_structural_features(_signal())
    tracks = (
        TrackSegment(0, 70, "matched", track_id="a", title="First", artist="Test",
                     first_detection=0, last_detection=65, detection_count=2),
        TrackSegment(80, 104, "matched", track_id="b", title="Second", artist="Test",
                     first_detection=80, last_detection=100, detection_count=2),
    )
    analysis = analyze_events(features, EventConfig(), tracks)
    transitions = [event for event in analysis.events if event.type == "transition"]
    assert len(transitions) == 1
    assert {event.source for event in analysis.candidates if event.type == "transition"} == {"recognition", "audio_analysis"}
    assert transitions[0].source == "recognition"
    assert transitions[0].start_time <= 74 <= transitions[0].end_time


def test_consolidation_retains_raw_candidates_and_orders_events():
    drop = SetEvent("drop", 19, 18, 20, 0.5, {"rms_change": 0.5}, "Intensity increased")
    stronger = replace(drop, timestamp=21, start_time=20, end_time=22, confidence=0.8)
    later = replace(drop, timestamp=42, start_time=41, end_time=43)
    invalid = replace(drop, timestamp=float("nan"))
    analysis = consolidate_events([later, invalid, stronger, drop], 50, EventConfig())
    assert [event.timestamp for event in analysis.candidates] == [19, 21, 42]
    assert [event.timestamp for event in analysis.events] == [21, 42]
    assert [event.event_id for event in analysis.events] == ["event_001", "event_002"]
    assert not consolidate_events([], 50, EventConfig()).events


def test_short_stable_audio_returns_empty_events():
    features = extract_structural_features(_signal(2))
    assert not analyze_events(features, EventConfig()).events


def test_gradual_rhythmic_return_in_pcm_does_not_trigger_a_drop():
    analysis = analyze_events(extract_structural_features(_signal(gradual=True)), EventConfig())
    assert sum(event.type == "breakdown" for event in analysis.events) == 1
    assert not any(event.type == "drop" for event in analysis.events)


def test_overlapping_breakdowns_keep_the_entire_interval_and_strongest_evidence():
    first = SetEvent("breakdown", 8, 8, 15, 0.6, {"rms_reduction": 0.6}, "Reduced intensity")
    strongest = replace(first, timestamp=17, start_time=17, end_time=24, confidence=0.9,
                        evidence={"rms_reduction": 0.9})
    bridge = replace(first, timestamp=14, start_time=14, end_time=18)
    analysis = consolidate_events([strongest, bridge, first], 30, EventConfig())

    assert len(analysis.candidates) == 3
    (event,) = analysis.events
    assert (event.timestamp, event.start_time, event.end_time) == (8, 8, 24)
    assert event.confidence == 0.9
    assert event.evidence == {"rms_reduction": 0.9, "duration_s": 16}
