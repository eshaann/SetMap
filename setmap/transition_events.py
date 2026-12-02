"""Candidate transitions from sustained timbre changes or fingerprint evidence."""

from collections.abc import Sequence
from unicodedata import normalize

import numpy as np

from setmap.event_schema import EventConfig, SetEvent, StructuralFeatures
from setmap.recognition_schema import TrackSegment

_CONTEXT_S = 5.0
_GUARD_S = 1.0
_MIN_RMS_BALANCE = 0.65


def _distribution(values: np.ndarray) -> np.ndarray:
    totals = values.sum(axis=-1, keepdims=True)
    return np.divide(values, totals, out=np.zeros_like(values), where=totals > 0)


def _hellinger(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return np.linalg.norm(np.sqrt(left) - np.sqrt(right), axis=-1) / np.sqrt(2)


def _audio_candidates(features: StructuralFeatures, config: EventConfig) -> list[SetEvent]:
    """Compare independently sustained spectral shapes on either side of a split."""
    times = features.times
    band_power = np.asarray(features.timbre, dtype=float)
    if (
        not 0 < features.hop_s <= features.duration_s
        or band_power.ndim != 2
        or band_power.shape[0] != len(times)
        or band_power.shape[1] < 2
        or features.rms.shape != times.shape
    ):
        return []
    side = max(3, round(_CONTEXT_S / features.hop_s))
    guard = max(1, round(_GUARD_S / features.hop_s))
    splits = np.arange(side + guard, len(times) - side - guard + 1)
    if splits.size == 0:
        return []

    # Leakage into adjacent octave bands softens changes from a note crossing a band edge.
    valid_bands = np.all(np.isfinite(band_power) & (band_power >= 0), axis=1)
    band_power = np.where(valid_bands[:, None], band_power, 0)
    padded = np.pad(band_power, ((0, 0), (1, 1)), mode="edge")
    shape = _distribution(0.2 * padded[:, :-2] + 0.6 * padded[:, 1:-1] + 0.2 * padded[:, 2:])
    offsets = np.arange(side)
    before_indices = splits[:, None] - guard - side + offsets
    after_indices = splits[:, None] + guard + offsets
    before_frames, after_frames = shape[before_indices], shape[after_indices]
    before = _distribution(np.mean(before_frames, axis=1))
    after = _distribution(np.mean(after_frames, axis=1))
    novelty = _hellinger(before, after)
    internal = np.maximum(
        _hellinger(before_frames, before[:, None]).max(axis=1),
        _hellinger(after_frames, after[:, None]).max(axis=1),
    )
    before_rms = np.median(features.rms[before_indices], axis=1)
    after_rms = np.median(features.rms[after_indices], axis=1)
    lower = np.minimum(before_rms, after_rms)
    higher = np.maximum(before_rms, after_rms)
    balance = np.divide(lower, higher, out=np.zeros_like(lower), where=higher > 0)
    valid_rms = features.rms[np.isfinite(features.rms) & (features.rms >= 0)]
    if not valid_rms.size:
        return []
    signal_floor = max(1e-4, 0.1 * float(np.percentile(valid_rms, 75)))
    usable = (
        (lower >= signal_floor)
        & (balance >= _MIN_RMS_BALANCE)
        & np.all(before_frames.sum(axis=-1) > 0, axis=-1)
        & np.all(after_frames.sum(axis=-1) > 0, axis=-1)
    )
    if not np.any(usable):
        return []
    typical = float(np.median(novelty[usable]))
    deviation = float(np.median(np.abs(novelty[usable] - typical)))
    threshold = max(0.38 - 0.16 * config.sensitivity, min(0.46, typical + 3 * deviation))
    qualifies = usable & (novelty >= threshold) & (internal <= 0.22) & (novelty - internal >= 0.16)
    positions = np.flatnonzero(qualifies)
    runs = np.split(positions, np.flatnonzero(np.diff(positions) > 1) + 1)
    events = []
    for run in runs:
        if not run.size:
            continue
        best = run[np.isclose(novelty[run], novelty[run].max(), atol=1e-5)]
        midpoint = (run[0] + run[-1]) / 2
        position = int(best[np.argmin(np.abs(best - midpoint))])
        split = splits[position]
        timestamp = float((times[split - 1] + times[split]) / 2)
        uncertainty = max(features.window_s, features.hop_s)
        score = 0.24 + 0.38 * novelty[position] - 0.15 * internal[position]
        events.append(SetEvent(
            "transition", timestamp, max(0, timestamp - uncertainty),
            min(features.duration_s, timestamp + uncertainty), float(min(0.62, score)),
            {
                "spectral_novelty": float(novelty[position]),
                "within_context_novelty": float(internal[position]),
                "novelty_threshold": threshold,
                "rms_balance": float(balance[position]),
                "context_seconds_per_side": side * features.hop_s,
            },
            "Possible transition from a sustained change in spectral balance.",
        ))
    return events


def _metadata(segment: TrackSegment) -> tuple[str, str]:
    artist, title = (
        " ".join(normalize("NFKC", value or "").casefold().split())
        for value in (segment.artist, segment.title)
    )
    return artist, title


def _same_track(left: TrackSegment, right: TrackSegment) -> bool:
    if left.track_id and right.track_id:
        return left.track_id == right.track_id
    return all(_metadata(left)) and _metadata(left) == _metadata(right)


def detect_transition_events(
    features: StructuralFeatures,
    config: EventConfig,
    segments: Sequence[TrackSegment] = (), *,
    retain_overlapping_audio: bool = False,
) -> list[SetEvent]:
    """Combine spectral and recognition candidates without asserting exact cuts."""
    acoustic = _audio_candidates(features, config)
    matched = sorted(
        (segment for segment in segments
         if segment.status == "matched" and segment.detection_count > 0
         and (segment.track_id or all(_metadata(segment)))
         and segment.first_detection is not None and segment.last_detection is not None
         and 0 <= segment.first_detection <= segment.last_detection <= features.duration_s),
        key=lambda segment: segment.first_detection,
    )
    recognition_events = []
    for left, right in zip(matched, matched[1:]):
        if _same_track(left, right):
            continue
        start, end = left.last_detection, right.first_detection
        if end <= start:
            continue
        # The clip edges suggest a narrower region, while the raw detection times
        # remain the bounds of the candidate interval.
        gap_start = max(start, min(end, left.end_estimate))
        gap_end = min(end, max(gap_start, right.start_estimate))
        reference = (gap_start + gap_end) / 2
        peak = max(
            (event for event in acoustic if start <= event.timestamp <= end),
            key=lambda event: (event.evidence["spectral_novelty"], -abs(event.timestamp - reference)),
            default=None,
        )
        support = min(left.detection_count, right.detection_count)
        if support < 2 and peak is None:
            continue
        unknown_gap = any(
            segment.status == "unknown" and segment.start_estimate < end and segment.end_estimate > start
            for segment in segments
        )
        evidence = {
            "previous_track": left.title or left.track_id or "Recognized track",
            "next_track": right.title or right.track_id or "Recognized track",
            "previous_detections": left.detection_count,
            "next_detections": right.detection_count,
            "previous_detection_s": start,
            "next_detection_s": end,
            "recognition_coverage": "Includes unknown audio" if unknown_gap else "Neighboring track evidence",
        }
        score = 0.49 + 0.07 * min(3, support) - min(0.20, (end - start) / 600)
        if peak:
            evidence["spectral_novelty"] = peak.evidence["spectral_novelty"]
            evidence["novelty_peak_s"] = peak.timestamp
            score += 0.16 * peak.evidence["spectral_novelty"]
        recognition_events.append(SetEvent(
            "transition", peak.timestamp if peak else reference, start, end,
            float(np.clip(score, 0, 0.80)), evidence,
            "Track identity changes across a recognition gap." if unknown_gap
            else "Neighboring fingerprint detections identify different tracks.",
            "recognition",
        ))

    # Keep the recognition-assisted interpretation where both sources overlap.
    # A timbre change inside two sightings of the same track is ambiguous.
    events = [
        event for event in acoustic
        if (retain_overlapping_audio
            or not any(match.start_time <= event.timestamp <= match.end_time for match in recognition_events))
        and not any(segment.detection_count >= 2 and segment.first_detection <= event.timestamp <= segment.last_detection
                    for segment in matched)
    ]
    return sorted(events + recognition_events, key=lambda event: event.timestamp)
