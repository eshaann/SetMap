"""Sample decoded audio and obtain bounded, asynchronous ShazamIO observations."""

import asyncio
import io
import math
import wave
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import replace
from time import monotonic
from urllib.parse import urlsplit

import numpy as np

from setmap.recognition_schema import RecognitionConfig, TrackObservation

PROVIDER = "shazamio"
PROVIDER_VERSION = "0.9.0"


def sample_times(duration_s: float, config: RecognitionConfig) -> list[float]:
    """Sample from zero at regular intervals, skipping a very short trailing clip."""
    if not math.isfinite(duration_s) or duration_s < 0:
        raise ValueError("Recognition requires a finite, nonnegative duration.")
    if not math.isfinite(config.interval_s) or config.interval_s < 1:
        raise ValueError("Recognition interval must be at least one second.")
    if not math.isfinite(config.clip_s) or not 1 <= config.clip_s <= 12:
        raise ValueError("Recognition clip length must be between 1 and 12 seconds.")
    if duration_s == 0:
        return []
    minimum_tail = min(6, config.clip_s)
    return [
        timestamp
        for index in range(math.ceil(duration_s / config.interval_s))
        if (timestamp := index * config.interval_s) < duration_s
        and (index == 0 or duration_s - timestamp >= minimum_tail)
    ]


def _wav_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
    if not np.isfinite(audio).all():
        raise ValueError("Invalid samples.")
    data = np.rint(np.clip(audio, -1, 1) * 32767).astype("<i2")
    with io.BytesIO() as output:
        with wave.open(output, "wb") as wav:
            wav.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
            wav.writeframes(data.tobytes())
        return output.getvalue()


def _text(value: object) -> str | None:
    return value.strip() or None if isinstance(value, str) else None


def _url(value: object) -> str | None:
    value = _text(value)
    if value:
        try:
            parts = urlsplit(value)
            if parts.scheme in ("https", "http") and parts.hostname:
                return value
        except ValueError:
            pass
    return None


def _album(track: dict) -> str | None:
    if album := _text(track.get("album")):
        return album
    sections = track.get("sections")
    if isinstance(sections, list):
        for section in sections:
            if not isinstance(section, dict) or section.get("type") != "SONG":
                continue
            metadata = section.get("metadata")
            if isinstance(metadata, list):
                for entry in metadata:
                    if isinstance(entry, dict) and str(entry.get("title", "")).casefold() == "album":
                        if album := _text(entry.get("text")):
                            return album
    return None


def normalize_response(response: object, start: float, end: float) -> TrackObservation:
    """Accept Shazam's explicit no-match result and validate matched metadata."""
    invalid = TrackObservation(start, start, end, "error", error="Unexpected Shazam response.")
    if not isinstance(response, dict) or not isinstance(response.get("matches"), list):
        return invalid
    matches = response["matches"]
    track = response.get("track")
    if not matches:
        return TrackObservation(start, start, end, "no_match") if track is None else invalid
    if not isinstance(matches[0], dict) or not isinstance(track, dict):
        return invalid
    title = _text(track.get("title"))
    artist = _text(track.get("subtitle"))
    if not title or not artist:
        return invalid
    identity = track.get("key") or matches[0].get("id")
    track_id = str(identity) if type(identity) is int else _text(identity)
    images = track.get("images")
    artwork = _url(images.get("coverart")) if isinstance(images, dict) else None
    return TrackObservation(
        start, start, end, "matched", track_id=track_id, title=title, artist=artist,
        album=_album(track), artwork_url=artwork, track_url=_url(track.get("url")),
    )


@asynccontextmanager
async def _provider():
    # Delay optional imports until an uncached clip needs a provider.
    from aiohttp import ClientConnectionError, ClientSession
    from shazamio import Shazam

    async with ClientSession() as session:
        class SingleAttemptHTTP:
            async def request(self, method, url, **kwargs):
                try:
                    async with session.request(method, url, **kwargs) as response:
                        response.raise_for_status()
                        return await response.json()
                except ClientConnectionError as exc:
                    raise ConnectionError("Shazam connection failed.") from exc

        yield Shazam(http_client=SingleAttemptHTTP())


def _failure(exc: Exception) -> tuple[str, bool]:
    if isinstance(exc, TimeoutError):
        return "Shazam request timed out.", True
    if isinstance(exc, (ConnectionError, OSError)):
        return "Shazam network connection failed.", True
    status = getattr(exc, "status", None)
    if isinstance(status, int) and status >= 400:
        transient = status in (408, 425, 429) or 500 <= status <= 599
        return f"Shazam returned HTTP {status}.", transient
    return "Shazam could not process this clip or returned an invalid response.", False


def _retry_after(exc: Exception) -> float | None:
    headers = getattr(exc, "headers", None)
    if headers is None:
        return None
    try:
        seconds = float(headers.get("Retry-After", ""))
    except (TypeError, ValueError):
        return None
    return seconds if math.isfinite(seconds) and seconds >= 0 else None


async def recognize_samples(
    audio: np.ndarray,
    sample_rate: int,
    config: RecognitionConfig,
    *,
    cached: dict[float, TrackObservation] | None = None,
    on_result: Callable[[TrackObservation], None] | None = None,
) -> list[TrackObservation]:
    """Recognize each scheduled clip once per run and return results in time order."""
    if audio.ndim != 1 or type(sample_rate) is not int or sample_rate < 1:
        raise ValueError("Recognition requires decoded mono audio and a positive sample rate.")
    if (type(config.concurrency) is not int or not 1 <= config.concurrency <= 8
            or type(config.retries) is not int or not 0 <= config.retries <= 4
            or not math.isfinite(config.timeout_s) or config.timeout_s <= 0):
        raise ValueError("Invalid recognition concurrency, retry count, or timeout.")

    starts = sample_times(audio.size / sample_rate, config)
    clips = {}
    for timestamp in starts:
        first = round(timestamp * sample_rate)
        last = min(first + round(config.clip_s * sample_rate), audio.size)
        if first < last:
            clips[timestamp] = (first, last)
    completed = {}
    pending = {}

    def save(timestamp: float, result: TrackObservation) -> None:
        completed[timestamp] = result
        if on_result is not None:
            on_result(result)

    for timestamp, (first, last) in clips.items():
        observation = (cached or {}).get(timestamp)
        if (observation and observation.status in ("matched", "no_match")
                and observation.sample_timestamp == timestamp
                and observation.clip_start == first / sample_rate
                and observation.clip_end == last / sample_rate):
            save(timestamp, observation)
        else:
            pending[timestamp] = (first, last)
    if not pending:
        return [completed[timestamp] for timestamp in clips]

    limiter = asyncio.Semaphore(config.concurrency)
    rate_limited = False
    consecutive_rate_limits = 0
    pause_until = 0.0
    pause_budget = min(config.timeout_s, 10.0)
    rate_limit_error = "Shazam returned HTTP 429. Remaining requests were paused for this run."

    async def lookup(provider, timestamp: float, first: int, last: int) -> None:
        nonlocal rate_limited, consecutive_rate_limits, pause_until
        start, end = first / sample_rate, last / sample_rate
        try:
            data = _wav_bytes(audio[first:last], sample_rate)
        except (TypeError, ValueError, wave.Error):
            save(timestamp, TrackObservation(timestamp, start, end, "error", error="Invalid decoded audio clip."))
            return
        for attempt in range(config.retries + 1):
            try:
                async with limiter:
                    while not rate_limited and (delay := pause_until - monotonic()) > 0:
                        await asyncio.sleep(delay)
                    if rate_limited:
                        save(timestamp, TrackObservation(timestamp, start, end, "error", error=rate_limit_error))
                        return
                    response = await asyncio.wait_for(provider.recognize(data), config.timeout_s)
            except Exception as exc:
                reason, retry = _failure(exc)
                backoff = 0.5 * 2 ** attempt
                if getattr(exc, "status", None) == 429:
                    consecutive_rate_limits += 1
                    delay = max(backoff, _retry_after(exc) or 0.0)
                    if (attempt == config.retries or consecutive_rate_limits > config.retries
                            or delay > pause_budget):
                        rate_limited = True
                        reason = rate_limit_error
                    else:
                        # A rate limit applies to the provider, including other workers.
                        pause_until = max(pause_until, monotonic() + delay)
                        continue
                elif retry and attempt < config.retries:
                    await asyncio.sleep(backoff)
                    continue
                save(timestamp, TrackObservation(timestamp, start, end, "error", error=reason))
                return
            consecutive_rate_limits = 0
            matched = normalize_response(response, timestamp, end)
            # The scheduled time can be between decoded sample boundaries.
            if start != timestamp:
                matched = replace(matched, clip_start=start)
            save(timestamp, matched)
            return

    try:
        async with _provider() as provider:
            async with asyncio.TaskGroup() as group:
                for timestamp, bounds in pending.items():
                    group.create_task(lookup(provider, timestamp, *bounds))
    except Exception as exc:
        reason = ("Install the optional ShazamIO dependency." if isinstance(exc, ImportError)
                  else "ShazamIO could not start or complete recognition.")
        for timestamp, (first, last) in pending.items():
            if timestamp not in completed:
                save(timestamp, TrackObservation(
                    timestamp, first / sample_rate, last / sample_rate, "error", error=reason
                ))
    return [completed[timestamp] for timestamp in clips]
