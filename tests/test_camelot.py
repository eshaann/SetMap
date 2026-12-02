from setmap.camelot import KEY_BY_CODE, KeySegment, build_wheel, harmonic_neighbors, key_segments
from setmap.schema import WindowFeatures


def test_camelot_wheel_has_correct_keys_and_relative_pairs():
    major = ("B", "F#", "C#", "Ab", "Eb", "Bb", "F", "C", "G", "D", "A", "E")
    minor = ("Ab", "Eb", "Bb", "F", "C", "G", "D", "A", "E", "B", "F#", "C#")
    expected = {
        f"{number}{ring}": f"{note} {mode}"
        for ring, mode, notes in (("A", "minor", minor), ("B", "major", major))
        for number, note in enumerate(notes, 1)
    }
    assert KEY_BY_CODE == expected
    for number in range(1, 13):
        assert harmonic_neighbors(f"{number}B")[2] == f"{number}A"
        assert harmonic_neighbors(f"{number}A")[2] == f"{number}B"
    assert harmonic_neighbors("12A") == ("11A", "1A", "12B")

    figure = build_wheel("8B", "1A")
    assert {code: key for ring in (figure.data[0], figure.data[2]) for code, key in ring.customdata} == expected
    assert list(figure.data[2].marker.color).index("#237D69") == 7
    assert figure.layout.annotations[0].text == "8B"
    assert build_wheel(None).layout.annotations[0].text == "Unknown"


def test_key_segments_preserve_uncovered_and_uncertain_ranges():
    windows = [
        WindowFeatures(0, 10, 5, camelot="8B", key_confidence=0.6),
        WindowFeatures(10, 20, 15, camelot="8B", key_confidence=0.8),
        WindowFeatures(25, 30, 27.5, raw_camelot="9B", key_status="ambiguous"),
        WindowFeatures(30, 40, 35, camelot="9B", key_confidence=0.9),
    ]
    assert key_segments(windows, 45) == [
        KeySegment(0, 20, "8B", "C major", 0.7),
        KeySegment(20, 30, None, None, None),
        KeySegment(30, 40, "9B", "G major", 0.9),
        KeySegment(40, 45, None, None, None),
    ]
