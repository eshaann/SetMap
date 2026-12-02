"""Detect sustained structural changes and describe the measured chapter features."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite
from statistics import median

from setmap.camelot import KEY_BY_CODE
from setmap.event_schema import SetEvent
from setmap.recognition_schema import TrackSegment
from setmap.schema import AnalysisResult


@dataclass(frozen=True)
class Chapter:
    chapter_id: str
    start_time: float
    end_time: float
    label: str
    description: str
    evidence: dict


def _series(result: AnalysisResult, feature: str) -> list[tuple[float, float]]:
    rows = result.feature_windows.get(feature, result.windows)
    values = []
    for row in rows:
        if not result.segment_start_s <= row.center_s < result.segment_end_s:
            continue
        if feature == "energy":
            value = row.smoothed_energy if row.smoothed_energy is not None else row.energy
        elif feature == "bpm":
            value = row.bpm if (row.bpm_confidence or 0) >= 0.4 else None
        else:
            value = row.danceability if row.ai_status == "ok" else None
        if value is not None and isfinite(value):
            values.append((row.center_s, value))
    return sorted(values)


def _between(series, start, end) -> list[float]:
    return [value for time, value in series if start <= time < end]


def _shift(series, start, split, end, support) -> float | None:
    before = _between(series, start, split)
    after = _between(series, split, end)
    if len(before) >= support and len(after) >= support:
        return median(after) - median(before)
    return None


def _boundaries(start, end, energy, tempo, events, min_duration_s) -> list[float]:
    local_changes = {}
    for series, scale in ((energy, 0.18), (tempo, 6.0)):
        for left, right in zip(series, series[1:]):
            split = (left[0] + right[0]) / 2
            strength = abs(right[1] - left[1]) / scale
            local_changes[split] = max(local_changes.get(split, 0), strength)
    event_scores: dict[float, float] = {}
    for event in events:
        if event.confidence < 0.65:
            continue
        if event.type in {"breakdown", "buildup", "peak_energy"} and (
            event.end_time - event.start_time >= min(30.0, min_duration_s / 3)
        ):
            event_scores[event.start_time] = 1.10
        elif event.type in {"drop", "transition"}:
            event_scores[event.timestamp] = max(event_scores.get(event.timestamp, 0), 0.35)
    candidates = local_changes.keys() | event_scores.keys()
    context = min(90.0, max(45.0, min_duration_s * 2 / 3))
    scored = []
    for time in candidates:
        if time - start < min_duration_s or end - time < min_duration_s:
            continue
        energy_shift = _shift(energy, time - context, time, time + context, 3)
        bpm_shift = _shift(tempo, time - context, time, time + context, 2)
        # Median differences across both context windows must exceed 0.18
        # relative energy or 6 BPM unless supported by a sustained event.
        score = max(abs(energy_shift or 0) / 0.18, abs(bpm_shift or 0) / 6)
        score += event_scores.get(time, 0)
        if score >= 1:
            scored.append((score, local_changes.get(time, 0), time))
    chosen = []
    for _, _, time in sorted(scored, key=lambda item: (-item[0], -item[1], item[2])):
        if all(abs(time - prior) >= min_duration_s for prior in chosen):
            chosen.append(time)
    return [start, *sorted(chosen), end]


def _chapter_evidence(result, start, end, energy, tempo, dance, events, tracks) -> dict:
    energy_values = _between(energy, start, end)
    tempos = _between(tempo, start, end)
    danceability = _between(dance, start, end)
    energy_trend = None
    energy_change = None
    if len(energy_values) >= 4:
        count = max(2, len(energy_values) // 3)
        energy_change = median(energy_values[-count:]) - median(energy_values[:count])
        energy_trend = (
            "rising" if energy_change >= 0.10 else "falling" if energy_change <= -0.10 else "steady"
        )
    danceability_change = None
    if len(danceability) >= 4:
        count = max(2, len(danceability) // 3)
        danceability_change = median(danceability[-count:]) - median(danceability[:count])
    reliable_keys = Counter(
        row.camelot for row in result.feature_windows.get("key", result.windows)
        if start <= row.center_s < end and row.camelot in KEY_BY_CODE
        and (row.key_confidence or 0) >= 0.2 and row.key_status in (None, "measured")
    )
    common = reliable_keys.most_common(2)
    dominant_key = common[0][0] if common and (len(common) == 1 or common[0][1] > common[1][1]) else None
    event_counts = Counter(event.type for event in events if start <= event.timestamp < end)
    track_count = sum(
        row.status == "matched" and row.start_estimate < end and row.end_estimate > start
        for row in tracks
    )
    return {
        "energy_median": round(median(energy_values), 3) if energy_values else None,
        "energy_trend": energy_trend,
        "energy_change": round(energy_change, 3) if energy_change is not None else None,
        "bpm_median": round(median(tempos), 2) if tempos else None,
        "bpm_min": round(min(tempos), 2) if tempos else None,
        "bpm_max": round(max(tempos), 2) if tempos else None,
        "camelot": dominant_key,
        "danceability_median": round(median(danceability), 3) if danceability else None,
        "danceability_samples": len(danceability),
        "danceability_change": round(danceability_change, 3) if danceability_change is not None else None,
        "events": dict(sorted(event_counts.items())),
        "recognized_track_spans": track_count,
    }


def _describe(evidence: dict, breakdown: bool) -> tuple[str, str]:
    energy, trend = evidence["energy_median"], evidence["energy_trend"]
    if breakdown:
        label = "Breakdown passage"
    elif trend == "rising":
        label = "Building momentum"
    elif trend == "falling":
        label = "Easing intensity"
    elif energy is not None and energy >= 0.65:
        label = "High-energy passage"
    elif energy is not None and energy <= 0.25:
        label = "Lower-energy passage"
    elif trend == "steady":
        label = "Steady energy"
    else:
        label = "Analyzed passage"

    details = []
    if energy is not None:
        details.append(f"Median relative energy is {energy:.2f}.")
    if trend:
        trend_text = {
            "falling": "falls", "rising": "rises", "steady": "holds steady",
        }[trend]
        details.append(f"Measured energy {trend_text} from the first to the final observations.")
    if evidence["bpm_median"] is not None:
        details.append(f"Median reliable tempo is {evidence['bpm_median']:g} BPM.")
    if evidence["camelot"]:
        details.append(f"The most observed reliable Camelot key is {evidence['camelot']}.")
    if evidence["danceability_median"] is not None:
        details.append(
            f"Median MusiCNN score is {evidence['danceability_median']:.2f} "
            f"across {evidence['danceability_samples']} measured windows."
        )
        change = evidence["danceability_change"]
        if change is not None and abs(change) >= 0.1:
            direction = "rises" if change > 0 else "falls"
            details.append(f"The measured MusiCNN score {direction} by {abs(change):.2f} from early to late windows.")
    for event_type, count in evidence["events"].items():
        name = event_type.replace("_", " ")
        details.append(f"{count} {name} candidate{'s' if count != 1 else ''} in this chapter.")
    tracks = evidence["recognized_track_spans"]
    if tracks:
        details.append(f"Recognition supports {tracks} overlapping track span{'s' if tracks != 1 else ''}.")
    return label, " ".join(details) or "No reliable measurements are available for this chapter."


def generate_chapters(
    result: AnalysisResult, events: Sequence[SetEvent] = (), tracks: Sequence[TrackSegment] = (),
    *, min_duration_s: float = 90.0,
) -> list[Chapter]:
    """Return chronological chapters on the recording's absolute time axis."""
    if not isfinite(min_duration_s) or min_duration_s <= 0:
        raise ValueError("Minimum chapter duration must be positive and finite.")
    start, end = result.segment_start_s, result.segment_end_s
    if end <= start:
        return []
    energy, tempo, dance = (_series(result, feature) for feature in ("energy", "bpm", "danceability"))
    boundaries = _boundaries(start, end, energy, tempo, events, min_duration_s)
    chapters = []
    for index, (left, right) in enumerate(zip(boundaries, boundaries[1:]), 1):
        evidence = _chapter_evidence(result, left, right, energy, tempo, dance, events, tracks)
        breakdown = any(
            event.type == "breakdown" and event.confidence >= 0.65
            and left <= event.start_time < right and event.end_time - event.start_time >= 15
            for event in events
        )
        label, description = _describe(evidence, breakdown)
        chapters.append(Chapter(f"chapter_{index:02}", left, right, label, description, evidence))
    return chapters
