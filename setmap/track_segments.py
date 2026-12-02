"""Summarize fingerprint observations as approximate timeline spans."""

from collections import defaultdict
from dataclasses import replace
import math
from statistics import median
from unicodedata import normalize

from setmap.recognition_schema import TrackObservation, TrackSegment

Identity = tuple[str, ...]


def _metadata_identity(observation: TrackObservation) -> tuple[str, str] | None:
    if observation.status != "matched" or not observation.artist or not observation.title:
        return None
    artist, title = (
        " ".join(normalize("NFKC", value).casefold().split())
        for value in (observation.artist, observation.title)
    )
    return (artist, title) if artist and title else None


def _identities(observations: list[TrackObservation]) -> list[Identity | None]:
    metadata_keys = [_metadata_identity(observation) for observation in observations]
    aliases = defaultdict(set)
    for observation, metadata in zip(observations, metadata_keys):
        if metadata and observation.track_id:
            aliases[metadata].add(observation.track_id)

    identities = []
    for observation, metadata in zip(observations, metadata_keys):
        if metadata is None:
            identities.append(None)
        elif observation.track_id:
            identities.append(("id", observation.track_id))
        elif len(aliases[metadata]) == 1:
            identities.append(("id", next(iter(aliases[metadata]))))
        else:
            identities.append(("metadata", *metadata))
    return identities


def _group_observations(
    observations: list[TrackObservation], identities: list[Identity | None],
) -> list[tuple[Identity | None, list[TrackObservation]]]:
    differences = [
        right.sample_timestamp - left.sample_timestamp
        for left, right in zip(observations, observations[1:])
        if right.sample_timestamp > left.sample_timestamp
    ]
    interval = median(differences) if differences else 0

    def neighbors(first: int, last: int) -> bool:
        span = observations[last].sample_timestamp - observations[first].sample_timestamp
        return span <= interval * (last - first + 0.5)

    processed = identities.copy()
    for index in range(1, len(identities) - 1):
        before, current, after = identities[index - 1:index + 2]
        if before is None or before != after or not neighbors(index - 1, index + 1):
            continue
        if current is None and observations[index].status in {"no_match", "error"}:
            processed[index] = before
        elif current is not None and current != before:
            repeated = (
                index >= 2 and identities[index - 2] == before and neighbors(index - 2, index - 1)
            ) or (
                index + 2 < len(identities) and identities[index + 2] == after
                and neighbors(index + 1, index + 2)
            )
            if repeated:
                processed[index] = None

    groups: list[tuple[Identity | None, list[TrackObservation]]] = []
    for index, (observation, identity) in enumerate(zip(observations, processed)):
        if groups and groups[-1][0] == identity and neighbors(index - 1, index):
            groups[-1][1].append(observation)
        else:
            # If samples are unusually far apart, reserve the intervening span as unknown.
            if groups and not neighbors(index - 1, index):
                groups.append((None, []))
            groups.append((identity, [observation]))
    return groups


def consolidate_tracks(observations: list[TrackObservation], duration_s: float) -> list[TrackSegment]:
    """Cover the recording with supported tracks, possible transitions, and unknowns.

    Track spans use the outer successful clip edges. At most one bracketed miss
    can be joined into a span. Its raw observation never becomes a match.
    """
    if not math.isfinite(duration_s) or duration_s <= 0:
        return []
    ordered = sorted(
        (observation for observation in observations
         if 0 <= observation.clip_start < observation.clip_end <= duration_s
         and 0 <= observation.sample_timestamp < observation.clip_end),
        key=lambda observation: observation.sample_timestamp,
    )
    groups = _group_observations(ordered, _identities(ordered))

    matches: list[tuple[int, TrackSegment, float, float]] = []
    for index, (identity, group) in enumerate(groups):
        if identity is None:
            continue
        evidence = [observation for observation in group if observation.status == "matched"]
        first, last = evidence[0], evidence[-1]
        representative = next((row for row in evidence if row.track_id), first)
        count = len(evidence)
        segment = TrackSegment(
            first.clip_start, last.clip_end, "matched",
            track_id=representative.track_id, title=representative.title, artist=representative.artist,
            first_detection=first.sample_timestamp, last_detection=last.sample_timestamp,
            detection_count=count, confidence="high" if count >= 3 else "medium" if count == 2 else "low",
            track_url=next((row.track_url for row in evidence if row.track_url), None),
        )
        matches.append((index, segment, (first.clip_start + first.clip_end) / 2,
                        (last.clip_start + last.clip_end) / 2))

    timeline: list[TrackSegment] = []
    cursor = 0.0
    previous_index = None
    for position, (index, segment, _, last_center) in enumerate(matches):
        start = max(cursor, segment.start_estimate)
        end = segment.end_estimate
        if position + 1 < len(matches):
            next_index, next_segment, next_center, _ = matches[position + 1]
            if end > next_segment.start_estimate:
                # A shared clip span supports uncertainty between the two centers.
                overlap_end = min(end, next_segment.end_estimate)
                end = max(next_segment.start_estimate, min(last_center, next_center, overlap_end))
                next_start = min(overlap_end, max(end, next_center))
                matches[position + 1] = (
                    next_index, replace(next_segment, start_estimate=next_start), next_center,
                    matches[position + 1][3],
                )
        if start < end:
            if start > cursor:
                status = "transition" if previous_index is not None and previous_index + 1 == index else "unknown"
                timeline.append(TrackSegment(cursor, start, status))
            timeline.append(replace(segment, start_estimate=start, end_estimate=end))
            cursor = end
            previous_index = index
    if cursor < duration_s:
        timeline.append(TrackSegment(cursor, duration_s, "unknown"))
    return timeline
