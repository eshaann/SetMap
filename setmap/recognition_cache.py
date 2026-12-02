"""Persistent cache of completed ShazamIO observations."""

from dataclasses import asdict
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import math
import os
from pathlib import Path
import tempfile

from setmap.recognition_schema import RecognitionConfig, TrackObservation

_CACHE_VERSION = 1
_PROVIDER = "shazamio"
_COMPLETED = {"matched", "no_match"}


def _default_directory() -> Path:
    override = os.environ.get("SETMAP_RECOGNITION_CACHE_DIR")
    if override:
        return Path(override).expanduser()
    xdg_root = os.environ.get("XDG_CACHE_HOME")
    root = Path(xdg_root).expanduser() if xdg_root else Path.home() / ".cache"
    return root / "setmap" / "recognition"


def _digest(payload: object) -> str:
    encoded = json.dumps(payload, sort_keys=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _observation_filename(timestamp: float, start: float, end: float) -> str:
    return _digest([float(timestamp), float(start), float(end)]) + ".json"


def _valid_observation(observation: TrackObservation, duration_s: float, sample_rate: int) -> bool:
    try:
        bounds = (observation.sample_timestamp, observation.clip_start, observation.clip_end)
        if not all(type(value) in (int, float) and math.isfinite(value) for value in bounds):
            return False
        if not 0 <= observation.clip_start < observation.clip_end <= duration_s:
            return False
        if not 0 <= observation.sample_timestamp < observation.clip_end:
            return False
        if observation.clip_start - observation.sample_timestamp > 1 / sample_rate:
            return False
        if observation.status not in _COMPLETED or observation.error is not None:
            return False
        fields = (
            observation.track_id, observation.title, observation.artist, observation.album,
            observation.artwork_url, observation.track_url,
        )
        if not all(value is None or isinstance(value, str) for value in fields):
            return False
        return observation.status == "no_match" or bool(observation.title and observation.artist)
    except (TypeError, ValueError):
        return False


class RecognitionCache:
    """Save each completed clip atomically so independent writers can coexist."""

    def __init__(self, directory: Path | None = None) -> None:
        self.directory = Path(directory) if directory is not None else _default_directory()
        try:
            self.provider_version = version(_PROVIDER)
        except PackageNotFoundError:
            self.provider_version = None

    def _bucket(
        self, content_hash: str, duration_s: float, sample_rate: int, config: RecognitionConfig,
    ) -> Path:
        identity = {
            "version": _CACHE_VERSION,
            "provider": _PROVIDER,
            "provider_version": self.provider_version,
            "content_hash": content_hash,
            "duration_s": float(duration_s),
            "sample_rate": sample_rate,
            "settings": {name: float(value) for name, value in asdict(config).items()},
        }
        return self.directory / _digest(identity)

    def load(
        self, content_hash: str, duration_s: float, sample_rate: int, config: RecognitionConfig,
    ) -> dict[float, TrackObservation]:
        observations = {}
        bucket = self._bucket(content_hash, duration_s, sample_rate, config)
        try:
            for path in bucket.glob("*.json"):
                try:
                    observation = TrackObservation(**json.loads(path.read_text(encoding="utf-8")))
                    if not _valid_observation(observation, duration_s, sample_rate):
                        continue
                    if path.name != _observation_filename(
                        observation.sample_timestamp, observation.clip_start, observation.clip_end,
                    ):
                        continue
                except (OSError, UnicodeError, TypeError, ValueError):
                    continue
                observations[observation.sample_timestamp] = observation
        except OSError:
            return observations
        return observations

    def save(
        self, content_hash: str, duration_s: float, sample_rate: int, config: RecognitionConfig,
        observations: list[TrackObservation],
    ) -> None:
        if not observations:
            return
        bucket = self._bucket(content_hash, duration_s, sample_rate, config)
        for observation in observations:
            if not _valid_observation(observation, duration_s, sample_rate):
                continue
            pending = None
            try:
                bucket.mkdir(mode=0o700, parents=True, exist_ok=True)
                target = bucket / _observation_filename(
                    observation.sample_timestamp, observation.clip_start, observation.clip_end,
                )
                with tempfile.NamedTemporaryFile(
                    mode="w", encoding="utf-8", prefix="pending-", dir=bucket, delete=False,
                ) as file:
                    pending = Path(file.name)
                    json.dump(asdict(observation), file, allow_nan=False)
                pending.replace(target)
            except OSError:
                # Recognition remains usable when the optional cache is unwritable.
                continue
            finally:
                if pending is not None:
                    try:
                        pending.unlink(missing_ok=True)
                    except OSError:
                        pass
