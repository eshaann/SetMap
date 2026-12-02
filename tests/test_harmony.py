"""Verify confidence and timeline semantics for harmonic comparisons."""

import pytest

from setmap.camelot import KEY_BY_CODE, KeySegment
from setmap.event_schema import SetEvent
from setmap.harmony import analyze_harmonic_progression, analyze_transition_harmony, classify_camelot_relationship


@pytest.mark.parametrize("number", range(1, 13))
@pytest.mark.parametrize("ring", ("A", "B"))
def test_conventional_relationships_for_all_camelot_keys(number, ring):
    code = f"{number}{ring}"
    other_ring = "B" if ring == "A" else "A"
    next_number = number % 12 + 1
    other_number = (number + 1) % 12 + 1
    assert classify_camelot_relationship(code, code) == "same_key"
    adjacent = f"{next_number}{ring}"
    assert classify_camelot_relationship(code, adjacent) == "adjacent"
    assert classify_camelot_relationship(adjacent, code) == "adjacent"
    assert classify_camelot_relationship(code, f"{number}{other_ring}") == "relative"
    assert classify_camelot_relationship(code, f"{next_number}{other_ring}") == "other"
    assert classify_camelot_relationship(code, f"{other_number}{ring}") == "other"
    assert classify_camelot_relationship(code, None) == "unknown"
    assert classify_camelot_relationship("13A", code) == "unknown"


def _key(start, end, code, confidence=0.7):
    return KeySegment(start, end, code, KEY_BY_CODE.get(code), confidence)


def test_progression_uses_absolute_boundaries_and_rejects_short_or_uncertain_regions():
    rows = [
        _key(1200, 1230, "8A", 0.7),
        _key(1230, 1260, "9A", 0.5),
        _key(1260, 1265, "11A", 0.8),
        _key(1265, 1290, "9B", 0.1),
        _key(1290, 1330, "9B", 0.9),
        _key(1330, 1360, "9A", 0.9),
    ]
    changes = analyze_harmonic_progression(rows)
    assert [item.timestamp for item in changes] == [1230, 1260, 1265, 1290, 1330]
    assert [item.relationship for item in changes] == ["adjacent", "unknown", "unknown", "unknown", "relative"]
    assert changes[0].previous_key == "A minor"
    assert changes[0].next_key == "E minor"
    assert changes[0].confidence == 0.5
    assert changes[1].evidence["next"] == "Key region too short"
    assert changes[1].next_camelot is None
    assert changes[3].evidence["previous"] == "Low key confidence"
    assert changes[3].confidence is None


def test_gaps_do_not_join_confident_regions():
    changes = analyze_harmonic_progression([_key(1200, 1300, "8A"), _key(1310, 1350, "9A")])
    assert len(changes) == 1
    assert changes[0].relationship == "unknown"
    assert (changes[0].start_time, changes[0].end_time) == (1300, 1310)


def test_transition_uses_sustained_evidence_outside_recognition_interval():
    recognition = SetEvent("transition", 1290, 1260, 1320, 0.7, {}, "", "recognition", "track-transition")
    acoustic = SetEvent("transition", 1300, 1297, 1303, 0.8, {}, "", "audio_analysis", "acoustic")
    regions = [
        _key(1200, 1260, "12A"),
        _key(1260, 1320, None, None),
        _key(1320, 1370, "1A", 0.8),
    ]
    changes = analyze_transition_harmony([acoustic, recognition], regions)
    assert len(changes) == 1
    change = changes[0]
    assert (change.timestamp, change.start_time, change.end_time) == (1290, 1260, 1320)
    assert (change.previous_camelot, change.next_camelot) == ("12A", "1A")
    assert change.relationship == "adjacent"
    assert change.transition_id == "track-transition"
    assert change.evidence["transition_source"] == "recognition"
    uncertain = analyze_transition_harmony([recognition], regions[:-1] + [_key(1320, 1330, "1A")])[0]
    assert uncertain.relationship == "unknown"


def test_transition_supports_same_key_when_one_region_brackets_candidate():
    event = SetEvent("transition", 1290, 1260, 1320, 0.7, {}, "", "recognition", "break")
    change = analyze_transition_harmony([event], [_key(1200, 1360, "8B")])[0]
    assert change.relationship == "same_key"
    assert change.evidence["previous_support_s"] == 60
    assert change.evidence["next_support_s"] == 40


def test_progression_display_queues_seek_for_the_shared_camelot_wheel():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_string("""
from setmap.camelot import KeySegment
from setmap.harmony import analyze_harmonic_progression, render_harmony_progression
from setmap.player import initialize_player

state = initialize_player("test", 3000)
regions = [
    KeySegment(1200, 1230.25, "8A", "A minor", 0.8),
    KeySegment(1230.25, 1260, "9A", "E minor", 0.6),
]
render_harmony_progression(analyze_harmonic_progression(regions), [], timestamp_key="test", duration_s=3000,
                           selected_s=state.position_s)
""").run()
    assert not app.exception
    assert "8A → 9A" in app.selectbox[0].options[0]
    assert any("Adjacent Camelot number" in item.value for item in app.markdown)
    app.button[0].click().run()
    assert not app.exception
    state = app.session_state["setmap_playback_state"][1]
    assert state.pending_seek.position_s == 1230.25
