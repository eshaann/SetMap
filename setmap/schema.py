"""Shared analysis contracts. Times use seconds and normalized scores use [0, 1]."""

from dataclasses import dataclass, field
from math import isfinite


MAX_SEGMENT_SECONDS = 1800.0


@dataclass(frozen=True)
class Segment:
    """A half-open range on the original recording timeline."""

    start_s: float
    end_s: float

    def __post_init__(self) -> None:
        if not (isfinite(self.start_s) and isfinite(self.end_s) and 0 <= self.start_s < self.end_s):
            raise ValueError("Segment bounds must be finite, nonnegative, and increasing.")

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s

    @classmethod
    def from_duration(cls, duration_s: float, start_s: float = 0.0) -> "Segment":
        """Select a full-length preview, or the whole recording when shorter."""
        if not (isfinite(duration_s) and duration_s > 0 and isfinite(start_s)):
            raise ValueError("Recording duration must be positive and both times must be finite.")
        start = min(max(0.0, start_s), max(0.0, duration_s - MAX_SEGMENT_SECONDS))
        return cls(start, min(duration_s, start + MAX_SEGMENT_SECONDS))

    def to_absolute(self, relative_s: float) -> float:
        return self.start_s + relative_s

    def to_relative(self, absolute_s: float) -> float:
        return absolute_s - self.start_s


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
    segment_start_s: float = 0.0

    @property
    def segment_end_s(self) -> float:
        """End of the decoded preview on the original recording timeline."""
        return self.segment_start_s + self.analyzed_duration_s
