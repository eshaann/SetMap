"""Provider tests use fake responses and never call Shazam."""

import asyncio
import io
import wave
from contextlib import asynccontextmanager

import numpy as np
import pytest

from setmap import recognition_backend as backend
from setmap.recognition_schema import RecognitionConfig, TrackObservation


def _install_provider(monkeypatch, recognize):
    class Provider:
        async def recognize(self, audio):
            return await recognize(audio)

    @asynccontextmanager
    async def provider():
        yield Provider()

    monkeypatch.setattr(backend, "_provider", provider)


def test_current_response_shape_preserves_available_metadata():
    response = {
        "matches": [{"id": "99"}],
        "track": {
            "key": "99",
            "title": " Title ",
            "subtitle": "Artist",
            "url": "https://www.shazam.com/track/99",
            "images": {"coverart": "https://images.example/album.png"},
            "sections": [{"type": "SONG", "metadata": [{"title": "Album", "text": "Album"}]}],
        },
    }
    observation = backend.normalize_response(response, 45, 57)
    assert observation == TrackObservation(
        45, 45, 57, "matched", "99", "Title", "Artist", "Album",
        "https://images.example/album.png", "https://www.shazam.com/track/99",
    )
    del response["track"]["key"]
    assert backend.normalize_response(response, 45, 57).track_id == "99"
    response["matches"] = [{}]
    response["track"]["url"] = "javascript:void(0)"
    observation = backend.normalize_response(response, 45, 57)
    assert observation.status == "matched"
    assert observation.track_id is observation.track_url is None


@pytest.mark.parametrize("payload", [{}, None, {"matches": 4}, {"matches": [{}]}, {"matches": [], "track": []}])
def test_malformed_response_is_an_error(payload):
    assert backend.normalize_response(payload, 0, 12).status == "error"


def test_sampling_short_and_trailing_clips_respects_actual_boundaries(monkeypatch):
    calls = []

    async def recognize(data):
        with wave.open(io.BytesIO(data)) as clip:
            assert (clip.getnchannels(), clip.getsampwidth(), clip.getframerate()) == (1, 2, 20)
            calls.append(clip.getnframes())
        return {"matches": []}

    _install_provider(monkeypatch, recognize)
    config = RecognitionConfig()
    short = asyncio.run(backend.recognize_samples(np.zeros(5 * 20), 20, config))
    tail = asyncio.run(backend.recognize_samples(np.zeros(52 * 20), 20, config))
    assert short == [TrackObservation(0, 0, 5, "no_match")]
    assert tail == [TrackObservation(0, 0, 12, "no_match"), TrackObservation(45, 45, 52, "no_match")]
    assert sorted(calls) == [100, 140, 240]
    assert backend.sample_times(50, config) == [0]
    assert backend.sample_times(900, config) == list(range(0, 900, 45))
    assert backend.sample_times(0, config) == []
    assert asyncio.run(backend.recognize_samples(np.zeros(0), 20, config)) == []


def test_invalid_samples_do_not_reach_provider(monkeypatch):
    async def unexpected(_data):
        pytest.fail("Invalid data must never reach the provider")

    _install_provider(monkeypatch, unexpected)
    config = RecognitionConfig()
    with pytest.raises(ValueError, match="mono"):
        asyncio.run(backend.recognize_samples(np.zeros((2, 100)), 20, config))
    observation, = asyncio.run(backend.recognize_samples(np.full(100, np.nan), 20, config))
    assert observation.status == "error"
    assert observation.error == "Invalid decoded audio clip."


def test_retry_after_network_failure_and_terminal_timeout(monkeypatch):
    sleeps = []
    calls = 0

    async def sleep(delay):
        sleeps.append(delay)

    async def recognize(_data):
        nonlocal calls
        calls += 1
        if calls < 3:
            raise ConnectionError("offline")
        return {"matches": []}

    async def timeout(_data):
        await asyncio.Future()

    monkeypatch.setattr(backend.asyncio, "sleep", sleep)
    _install_provider(monkeypatch, recognize)
    audio = np.zeros(100, dtype=np.float32)
    config = RecognitionConfig(timeout_s=0.01)
    observation, = asyncio.run(backend.recognize_samples(audio, 20, config))
    assert observation.status == "no_match"
    assert calls == 3
    assert sleeps == [0.5, 1]

    _install_provider(monkeypatch, timeout)
    observation, = asyncio.run(backend.recognize_samples(audio, 20, config))
    assert observation.status == "error"
    assert observation.error == "Shazam request timed out."
    assert sleeps == [0.5, 1, 0.5, 1]


def test_permanent_service_error_is_not_retried(monkeypatch):
    calls = 0

    class Forbidden(Exception):
        status = 403

    async def request(_data):
        nonlocal calls
        calls += 1
        raise Forbidden

    _install_provider(monkeypatch, request)
    result, = asyncio.run(backend.recognize_samples(np.zeros(100), 20, RecognitionConfig()))
    assert result.status == "error" and result.error == "Shazam returned HTTP 403."
    assert calls == 1


def test_cache_skip_and_concurrency_are_bounded(monkeypatch):
    in_flight = 0
    max_in_flight = 0
    calls = 0
    events = []

    async def recognize(_data):
        nonlocal in_flight, max_in_flight, calls
        in_flight += 1
        calls += 1
        max_in_flight = max(max_in_flight, in_flight)
        await asyncio.sleep(0.002)
        in_flight -= 1
        return {"matches": []}

    _install_provider(monkeypatch, recognize)
    cached = {0: TrackObservation(0, 0, 12, "no_match"), 45: TrackObservation(45, 45, 57, "error")}
    audio = np.zeros(200 * 20, dtype=np.float32)
    config = RecognitionConfig()
    results = asyncio.run(backend.recognize_samples(audio, 20, config, cached=cached, on_result=events.append))
    assert [obs.sample_timestamp for obs in results] == [0, 45, 90, 135, 180]
    assert sorted(events, key=lambda obs: obs.sample_timestamp) == results
    assert calls == 4 and max_in_flight == 2
    assert results[0] is cached[0]
    assert all(obs.status == "no_match" for obs in results)

    @asynccontextmanager
    async def unexpected():
        pytest.fail("A fully cached run must not initialize the provider")
        yield

    monkeypatch.setattr(backend, "_provider", unexpected)
    cached = {obs.sample_timestamp: obs for obs in results}
    assert asyncio.run(backend.recognize_samples(audio, 20, config, cached=cached)) == results


def test_retry_after_pauses_all_requests_and_excess_wait_stops_queue(monkeypatch):
    clock = 0.0
    starts = []

    class Limited(Exception):
        status = 429

        def __init__(self, retry_after):
            self.headers = {"Retry-After": retry_after}

    async def sleep(delay):
        nonlocal clock
        clock += delay

    async def request(_data):
        starts.append(clock)
        if len(starts) == 1:
            raise Limited("3")
        if len(starts) == 3:
            raise Limited("60")
        return {"matches": []}

    monkeypatch.setattr(backend, "monotonic", lambda: clock)
    monkeypatch.setattr(backend.asyncio, "sleep", sleep)
    _install_provider(monkeypatch, request)

    config = RecognitionConfig(concurrency=1)
    results = asyncio.run(backend.recognize_samples(np.zeros(200 * 20), 20, config))
    assert starts == [0.0, 3.0, 3.0]
    assert sum(row.status == "no_match" for row in results) == 1
    assert all("HTTP 429" in row.error for row in results if row.status == "error")


def test_persistent_rate_limit_stops_queued_clips(monkeypatch):
    calls = 0
    clock = 0.0

    class Limited(Exception):
        status = 429

    async def sleep(delay):
        nonlocal clock
        clock += delay

    async def request(_data):
        nonlocal calls
        calls += 1
        raise Limited

    monkeypatch.setattr(backend, "monotonic", lambda: clock)
    monkeypatch.setattr(backend.asyncio, "sleep", sleep)
    _install_provider(monkeypatch, request)

    config = RecognitionConfig(concurrency=1)
    results = asyncio.run(backend.recognize_samples(np.zeros(300 * 20), 20, config))
    assert calls == 3
    assert all(row.status == "error" and "HTTP 429" in row.error for row in results)
