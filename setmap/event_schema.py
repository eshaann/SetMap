"""Timestamped measurements and evidence for candidate DJ set events."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class StructuralFeatures:
    times: np.ndarray
    rms: np.ndarray
    low_rms: np.ndarray
    onset: np.ndarray
    timbre: np.ndarray
    duration_s: float
    window_s: float = 2.0
    hop_s: float = 1.0


@dataclass(frozen=True)
class EventConfig:
    sensitivity: float = 0.5
    min_breakdown_s: float = 6
    drop_prominence: float = 0.30
    drop_cooldown_s: float = 8
    event_separation_s: float = 5


@dataclass(frozen=True)
class SetEvent:
    type: str
    timestamp: float
    start_time: float
    end_time: float
    confidence: float
    evidence: dict[str, float | int | str]
    description: str
    source: str = "audio_analysis"
    event_id: str = ""


@dataclass(frozen=True)
class EventAnalysis:
    candidates: tuple[SetEvent, ...]
    events: tuple[SetEvent, ...]
