import numpy as np
import pytest

from setmap.schema import WindowFeatures
from setmap.tempo import measure_tempo, stabilize_tempo


def _click_onset(bpm, seconds):
    onset = np.zeros(seconds * 50, dtype=np.float32)
    clicks = np.rint(np.arange(0, onset.size, 3000 / bpm)).astype(int)
    onset[clicks[clicks < onset.size]] = 1
    return onset


def _record(index, bpm, confidence=0.8, duration=45):
    start = index * 15
    return WindowFeatures(start, start + duration, start + duration / 2,
                          bpm=bpm, raw_bpm=bpm, bpm_confidence=confidence)


@pytest.mark.parametrize("bpm", [75, 91, 128, 162])
def test_periodic_clicks_stay_within_two_bpm(bpm):
    measured = measure_tempo(_click_onset(bpm, 45), 24000, 480, 70, 200)
    assert measured["raw_bpm"] is not None
    assert measured["bpm"] == pytest.approx(bpm, abs=2)
    assert measured["bpm_confidence"] >= 0.4


def test_stable_click_windows_and_short_final_window():
    observations = [measure_tempo(_click_onset(128, duration), 24000, 480, 70, 200)
                    for duration in (45, 45, 20)]
    records = [WindowFeatures(index * 15, index * 15 + duration,
                              index * 15 + duration / 2, **observation)
               for index, (duration, observation) in enumerate(zip((45, 45, 20), observations))]
    stabilize_tempo(records)
    assert [record.bpm for record in records] == pytest.approx([128] * 3, abs=2)


def test_isolated_86_bpm_is_flagged_and_sustained_change_survives():
    records = [_record(i, bpm, confidence) for i, (bpm, confidence) in enumerate(
        [(129, .8), (86, .9), (128, .8), (129, .8), (86, .8), (86, .8)]
    )]
    stabilize_tempo(records)
    assert records[1].bpm is None
    assert records[1].raw_bpm == 86
    assert records[1].bpm_status == "isolated_conflict"
    assert [record.bpm for record in records[-2:]] == [86, 86]


def test_half_or_double_pulse_reconciled_with_reliable_neighbors():
    records = [_record(0, 150), _record(1, 75, .62), _record(2, 151)]
    stabilize_tempo(records)
    assert records[1].bpm == 150
    assert records[1].raw_bpm == 75
    assert records[1].bpm_status == "context_pulse"


def test_short_conflicting_tail_and_low_information():
    records = [_record(0, 129), _record(1, 130), _record(2, 86, .8, duration=20)]
    stabilize_tempo(records)
    assert records[-1].bpm is None
    assert records[-1].raw_bpm == 86
    silent = measure_tempo(np.zeros(500), 24000, 480, 70, 200)
    sparse = np.zeros(500)
    sparse[50] = 1
    assert silent["bpm"] is None
    assert measure_tempo(sparse, 24000, 480, 70, 200)["bpm"] is None



def test_sustained_change_on_click_sequences_remains_measured():
    observations = [measure_tempo(_click_onset(bpm, 45), 24000, 480, 70, 200)
                    for bpm in (128, 128, 128, 96, 96, 96)]
    records = [WindowFeatures(i * 15, i * 15 + 45, i * 15 + 22.5, **obs)
               for i, obs in enumerate(observations)]
    stabilize_tempo(records)
    assert [record.bpm for record in records] == pytest.approx([128] * 3 + [96] * 3, abs=2)


def test_full_confident_terminal_change_remains_measured():
    records = [_record(0, 129), _record(1, 130), _record(2, 86)]
    stabilize_tempo(records)
    assert records[-1].bpm == 86
