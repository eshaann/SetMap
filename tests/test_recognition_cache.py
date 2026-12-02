from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

from setmap.recognition_cache import RecognitionCache
from setmap.recognition_schema import RecognitionConfig, TrackObservation


def _observe(timestamp, status="no_match"):
    metadata = {"title": "Song", "artist": "Artist", "track_id": "id"} if status == "matched" else {}
    return TrackObservation(timestamp, timestamp, timestamp + 12, status, **metadata)


def test_persistent_cache_isolates_content_configuration_and_decoding(tmp_path):
    config = RecognitionConfig()
    no_match, match, error = _observe(0), _observe(45, "matched"), _observe(90, "error")
    cache = RecognitionCache(tmp_path)
    cache.save("recording-a", 120, 22050, config, [no_match, match, error])
    another_rerun = RecognitionCache(tmp_path)
    assert another_rerun.load("recording-a", 120, 22050, config) == {0: no_match, 45: match}
    assert another_rerun.load("recording-a", 120, 22050, replace(config, interval_s=45.0))
    assert not another_rerun.load("recording-b", 120, 22050, config)
    assert not another_rerun.load("recording-a", 110, 22050, config)
    assert not another_rerun.load("recording-a", 120, 16000, config)
    assert not another_rerun.load("recording-a", 120, 22050, replace(config, interval_s=60))
    assert not another_rerun.load("recording-a", 120, 22050, replace(config, clip_s=10))
    assert not another_rerun.load("recording-a", 120, 22050, replace(config, timeout_s=10))


def test_atomic_independent_writes_do_not_drop_other_clips(tmp_path):
    config = RecognitionConfig()
    observations = [_observe(0, "matched"), _observe(45)]

    def save(observation):
        RecognitionCache(tmp_path).save("hash", 120, 22050, config, [observation])

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(save, observations))
    assert RecognitionCache(tmp_path).load("hash", 120, 22050, config) == dict(
        zip((0, 45), observations)
    )
    assert not list(tmp_path.rglob("pending-*"))


def test_corrupt_or_unwritable_cache_can_be_recovered(tmp_path):
    config = RecognitionConfig()
    cache = RecognitionCache(tmp_path)
    cache.save("hash", 30, 22050, config, [_observe(0)])
    path, = tmp_path.rglob("*.json")
    path.write_text("{invalid", encoding="utf-8")
    assert not cache.load("hash", 30, 22050, config)
    cache.save("hash", 30, 22050, config, [_observe(0, "matched")])
    assert cache.load("hash", 30, 22050, config)[0].status == "matched"
    blocked = RecognitionCache(path)
    blocked.save("hash", 30, 22050, config, [_observe(0)])
    assert not blocked.load("hash", 30, 22050, config)


def test_configurable_cache_directory(tmp_path, monkeypatch):
    monkeypatch.setenv("SETMAP_RECOGNITION_CACHE_DIR", str(tmp_path))
    assert RecognitionCache().directory == tmp_path


def test_nominal_timestamp_can_precede_rounded_clip_start(tmp_path):
    observation = TrackObservation(1.02, 1.03, 2, "no_match")
    cache = RecognitionCache(tmp_path)
    cache.save("hash", 3, 50, RecognitionConfig(), [observation])
    assert cache.load("hash", 3, 50, RecognitionConfig()) == {1.02: observation}
