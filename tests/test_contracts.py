from dataclasses import FrozenInstanceError
from dataclasses import asdict

import pytest

from setmap.schema import AnalysisResult, WindowConfig, WindowFeatures


def test_default_window_config_is_frozen():
    config = WindowConfig()
    assert asdict(config) == {
        "window_seconds": 30.0,
        "hop_seconds": 15.0,
        "sample_rate": 22050,
        "max_duration_seconds": 1800.0,
        "min_window_seconds": 10.0,
        "tempo_min_bpm": 70.0,
        "tempo_max_bpm": 200.0,
        "bpm_window_seconds": 45.0,
        "bpm_hop_seconds": 15.0,
        "key_window_seconds": 60.0,
        "key_hop_seconds": 15.0,
        "energy_window_seconds": 15.0,
        "energy_hop_seconds": 10.0,
        "ai_window_seconds": 30.0,
        "ai_hop_seconds": 30.0,
    }
    with pytest.raises(FrozenInstanceError):
        config.hop_seconds = 10


def test_missing_window_estimates_and_warnings_defaults():
    config = WindowConfig()
    window = WindowFeatures(0, 30, 15)
    values = asdict(window)
    assert values.pop("ai_status") == "not_run"
    assert [values.pop(field) for field in ("start_s", "end_s", "center_s")] == [0, 30, 15]
    assert all(value is None for value in values.values())
    result = AnalysisResult("demo.wav", 30, 30, config, [window])
    result.warnings.append("Example warning")
    assert AnalysisResult("demo.wav", 30, 30, config, [window]).warnings == []
