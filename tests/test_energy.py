import pytest

from setmap.energy import normalize_energy
from setmap.schema import WindowFeatures


def _window(center, rms, onset=0):
    return WindowFeatures(center - 5, center + 5, center, raw_rms=rms, onset_strength=onset)


def test_per_recording_normalization_keeps_previous_weights_and_bounds():
    records = [_window(5, 0, 8), _window(15, 1, 4), _window(25, 2, 0)]
    normalize_energy(records)
    assert [record.energy for record in records] == pytest.approx([0.2, 0.5, 0.8])
    assert [record.smoothed_energy for record in records] == pytest.approx([0.5] * 3)


def test_trend_uses_actual_distances_and_available_edge_observations():
    records = [_window(5, 0), _window(25, 2), _window(45, 0), _window(80, 0)]
    normalize_energy(records)
    assert [record.center_s for record in records] == [5, 25, 45, 80]
    assert [record.energy for record in records] == [0, 1, 0, 0]
    assert [record.smoothed_energy for record in records] == pytest.approx([0.5, 1 / 3, 0.5, 0])


def test_empty_constant_and_single_observation_are_safe():
    normalize_energy([])
    for records in ([_window(5, 0)], [_window(5, 1, 4), _window(15, 1, 4)]):
        normalize_energy(records)
        assert all(record.energy == record.smoothed_energy == 0 for record in records)
