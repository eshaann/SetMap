from setmap.recognition_schema import TrackObservation
from setmap.track_segments import consolidate_tracks


def _detection(timestamp, track, *, status=None, artist=None, track_id=None):
    if track is None:
        return TrackObservation(timestamp, timestamp, timestamp + 12, status or "no_match")
    return TrackObservation(
        timestamp, timestamp, timestamp + 12, "matched",
        track_id=track_id, title=track, artist=artist or f"{track} Artist",
    )


def _geometry(segments):
    return [(segment.status, segment.start_estimate, segment.end_estimate) for segment in segments]


def test_repeated_matches_bridge_one_unknown_without_counting_it_as_evidence():
    observations = [
        _detection(0, "A", track_id="1"),
        _detection(45, None),
        _detection(90, "A", track_id="1"),
    ]
    segments = consolidate_tracks(list(reversed(observations)), 135)
    assert _geometry(segments) == [("matched", 0, 102), ("unknown", 102, 135)]
    match = segments[0]
    assert match.detection_count == 2
    assert match.confidence == "medium"
    assert (match.first_detection, match.last_detection) == (0, 90)
    assert observations[1].status == "no_match"


def test_changed_track_has_possible_transition_between_successful_clips():
    segments = consolidate_tracks([_detection(0, "A"), _detection(45, "B")], 75)
    assert _geometry(segments) == [
        ("matched", 0, 12), ("transition", 12, 45), ("matched", 45, 57), ("unknown", 57, 75),
    ]
    assert [(segment.title, segment.artist) for segment in segments if segment.status == "matched"] == [
        ("A", "A Artist"), ("B", "B Artist"),
    ]


def test_overlap_is_a_possible_transition_region():
    segments = consolidate_tracks([_detection(0, "A"), _detection(8, "B")], 20)
    assert _geometry(segments) == [("matched", 0, 8), ("transition", 8, 12), ("matched", 12, 20)]


def test_isolated_conflict_stays_raw_and_leaves_unknown_region():
    observations = [_detection(45 * index, track) for index, track in enumerate(("A", "A", "B", "A"))]
    segments = consolidate_tracks(observations, 147)
    assert _geometry(segments) == [("matched", 0, 57), ("unknown", 57, 135), ("matched", 135, 147)]
    assert observations[2].title == "B"
    assert segments[0].detection_count == 2
    assert segments[2].confidence == "low"


def test_long_gaps_failures_and_empty_observations_stay_unknown():
    observations = [
        _detection(20, "A"),
        _detection(65, None),
        _detection(110, None, status="error"),
        _detection(155, "A"),
    ]
    assert _geometry(consolidate_tracks(observations, 180)) == [
        ("unknown", 0, 20), ("matched", 20, 32), ("unknown", 32, 155),
        ("matched", 155, 167), ("unknown", 167, 180),
    ]
    assert _geometry(consolidate_tracks([], 180)) == [("unknown", 0, 180)]
    assert consolidate_tracks([], 0) == []


def test_identity_prefers_provider_id_and_uses_artist_and_title_as_fallback():
    first = _detection(0, "A", artist="The Artist", track_id="provider-id")
    same = _detection(45, " a ", artist=" the  artist ")
    different_artist = _detection(90, "A", artist="Other Artist")
    segments = [segment for segment in consolidate_tracks([first, same, different_artist], 110)
                if segment.status == "matched"]
    assert [segment.detection_count for segment in segments] == [2, 1]
    assert segments[0].track_id == "provider-id"

    two_ids = [first, _detection(45, "A", artist="The Artist", track_id="different-id")]
    assert sum(segment.status == "matched" for segment in consolidate_tracks(two_ids, 70)) == 2


def test_nominal_timestamp_can_precede_rounded_clip_start():
    observation = TrackObservation(1.02, 1.03, 2, "matched", title="A", artist="Artist")
    assert _geometry(consolidate_tracks([observation], 3)) == [
        ("unknown", 0, 1.03), ("matched", 1.03, 2), ("unknown", 2, 3),
    ]
