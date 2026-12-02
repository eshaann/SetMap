"""Shared analysis contracts. Times use seconds and normalized scores use [0, 1]."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class WindowConfig:
    window_seconds: float = 30.0
    hop_seconds: float = 15.0
    sample_rate: int = 22050
    max_duration_seconds: float = 1800.0
    min_window_seconds: float = 10.0
    tempo_min_bpm: float = 70.0
    tempo_max_bpm: float = 200.0
    bpm_window_seconds: float = 45.0
    bpm_hop_seconds: float = 15.0
    key_window_seconds: float = 60.0
    key_hop_seconds: float = 15.0
    energy_window_seconds: float = 15.0
    energy_hop_seconds: float = 10.0
    ai_window_seconds: float = 30.0
    ai_hop_seconds: float = 30.0


@dataclass
class WindowFeatures:
    start_s: float
    end_s: float
    center_s: float
    bpm: float | None = None
    bpm_confidence: float | None = None
    key: str | None = None
    camelot: str | None = None
    key_confidence: float | None = None
    energy: float | None = None
    danceability: float | None = None
    ai_status: str = "not_run"
    raw_rms: float | None = None
    onset_strength: float | None = None
    raw_bpm: float | None = None
    raw_key: str | None = None
    raw_camelot: str | None = None
    smoothed_energy: float | None = None
    bpm_status: str | None = None
    key_status: str | None = None


@dataclass
class AnalysisResult:
    source_name: str
    duration_s: float
    analyzed_duration_s: float
    config: WindowConfig
    windows: list[WindowFeatures]
    model_name: str | None = None
    warnings: list[str] = field(default_factory=list)
    cache_key: str | None = None
    feature_windows: dict[str, list[WindowFeatures]] = field(default_factory=dict)
