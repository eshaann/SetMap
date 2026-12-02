"""Run optional recognition on the decoded audio retained for playback."""

import asyncio
import csv
import io
import json
from collections.abc import Callable
from dataclasses import asdict, fields

import soundfile as sf

from setmap.recognition_backend import recognize_samples, sample_times
from setmap.recognition_cache import RecognitionCache
from setmap.recognition_schema import RecognitionConfig, TrackObservation, TrackSegment
from setmap.track_segments import consolidate_tracks


def run_recognition(
    playback_wav: bytes,
    content_hash: str,
    config: RecognitionConfig,
    *,
    force: bool = False,
    progress: Callable[[int, int], None] | None = None,
    cache: RecognitionCache | None = None,
) -> tuple[list[TrackObservation], list[TrackSegment]]:
    audio, sr = sf.read(io.BytesIO(playback_wav), dtype="float32")
    duration = len(audio) / sr
    total = len(sample_times(duration, config))
    cache = cache if cache is not None else RecognitionCache()
    cached = {} if force else cache.load(content_hash, duration, sr, config)
    done = 0

    def report(observation: TrackObservation) -> None:
        nonlocal done
        done += 1
        if progress:
            progress(done, total)

    if progress:
        progress(0, total)
    observations = asyncio.run(recognize_samples(audio, sr, config, cached=cached, on_result=report))
    cache.save(content_hash, duration, sr, config, observations)
    return observations, consolidate_tracks(observations, duration)


def recognition_json(observations: list[TrackObservation], segments: list[TrackSegment]) -> str:
    return json.dumps({
        "provider": "ShazamIO",
        "observations": [asdict(item) for item in observations],
        "segments": [asdict(item) for item in segments],
    }, indent=2, allow_nan=False)


def recognition_csv(
    items: list[TrackObservation] | list[TrackSegment],
    item_type: type[TrackObservation] | type[TrackSegment],
) -> str:
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=[field.name for field in fields(item_type)])
    writer.writeheader()
    for item in items:
        row = asdict(item)
        for key, value in row.items():
            # Provider metadata is untrusted text and may be opened in a spreadsheet.
            if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
                row[key] = "'" + value
        writer.writerow(row)
    return output.getvalue()
