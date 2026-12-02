"""Evidence and approximate spans for optional track recognition."""

from dataclasses import dataclass


@dataclass(frozen=True)
class RecognitionConfig:
    interval_s: float = 45
    clip_s: float = 12
    concurrency: int = 2
    retries: int = 2
    timeout_s: float = 15


@dataclass(frozen=True)
class TrackObservation:
    sample_timestamp: float
    clip_start: float
    clip_end: float
    status: str
    track_id: str | None = None
    title: str | None = None
    artist: str | None = None
    album: str | None = None
    artwork_url: str | None = None
    track_url: str | None = None
    error: str | None = None


@dataclass(frozen=True)
class TrackSegment:
    start_estimate: float
    end_estimate: float
    status: str
    track_id: str | None = None
    title: str | None = None
    artist: str | None = None
    first_detection: float | None = None
    last_detection: float | None = None
    detection_count: int = 0
    confidence: str | None = None
    track_url: str | None = None
