"""Decode uploaded media and partition mono samples into analysis windows."""

import json
import math
from pathlib import Path
import subprocess

import numpy as np

from .schema import WindowConfig


class DecodeError(ValueError):
    """FFmpeg could not read the supplied media."""


class InvalidAudioError(ValueError):
    """The decoded audio cannot be analyzed with the given settings."""


# Limit input to the expected containers and local protocols. In particular,
# uploaded bytes should never be interpreted as a remote playlist.
_INPUT_OPTIONS = [
    "-protocol_whitelist", "file,pipe",
    "-format_whitelist", "mp3,wav,mov,mp4,m4a,3gp,3g2,mj2",
]
_TIMEOUT_SECONDS = 120


def _run(command: list[str]) -> bytes:
    try:
        return subprocess.run(
            command, check=True, timeout=_TIMEOUT_SECONDS, capture_output=True,
            stdin=subprocess.DEVNULL,
        ).stdout
    except FileNotFoundError as exc:
        raise DecodeError(f"{command[0]} is required. Install FFmpeg and add it to PATH.") from exc
    except subprocess.TimeoutExpired as exc:
        raise DecodeError("Reading the media timed out.") from exc
    except subprocess.CalledProcessError as exc:
        raise DecodeError(
            "Could not read an audio stream. Upload a readable MP3, WAV, or MP4 file."
        ) from exc


def probe_duration(path: Path) -> float | None:
    """Read duration metadata for the first audio stream, when available."""
    output = _run([
        "ffprobe", "-v", "error", *_INPUT_OPTIONS, "-select_streams", "a:0",
        "-show_entries", "stream=index,duration:format=duration",
        "-of", "json", str(Path(path).resolve()),
    ])
    metadata = json.loads(output)
    streams = metadata.get("streams", [])
    if not streams:
        raise DecodeError("The uploaded file has no audio stream.")
    for duration in (streams[0].get("duration"), metadata.get("format", {}).get("duration")):
        try:
            seconds = float(duration)
        except (ValueError, TypeError):
            continue
        if math.isfinite(seconds) and seconds > 0:
            return seconds
    return None


def decode_audio(
    path: Path, sample_rate: int, *, max_duration_seconds: float | None = None,
    start_seconds: float = 0.0,
) -> np.ndarray:
    """Decode the first audio stream to mono float32 in the requested sample rate."""
    if not math.isfinite(start_seconds) or start_seconds < 0:
        raise InvalidAudioError("The audio start must be nonnegative and finite.")
    if max_duration_seconds is not None and (
        not math.isfinite(max_duration_seconds) or max_duration_seconds <= 0
    ):
        raise InvalidAudioError("The audio duration must be positive and finite.")
    command = ["ffmpeg", "-nostdin", "-v", "error", *_INPUT_OPTIONS]
    if start_seconds:
        # Input seeking jumps to the nearest seek point, then FFmpeg discards
        # the extra samples before the requested timestamp when transcoding.
        command.extend(["-ss", f"{start_seconds:.6f}"])
    command.extend([
        "-i", str(Path(path).resolve()), "-map", "0:a:0", "-vn", "-sn", "-dn",
        "-ac", "1", "-ar", str(sample_rate),
    ])
    if max_duration_seconds is not None:
        command.extend(["-t", f"{max_duration_seconds:.6f}"])
    command.extend(["-f", "f32le", "-acodec", "pcm_f32le", "pipe:1"])
    samples = np.frombuffer(_run(command), dtype="<f4")
    if samples.size == 0 or not np.isfinite(samples).all():
        raise InvalidAudioError("The decoded audio is empty or contains invalid samples.")
    return np.clip(samples, -1.0, 1.0).astype(np.float32, copy=False)


def make_windows(
    y: np.ndarray, sr: int, config: WindowConfig,
) -> list[tuple[float, float, np.ndarray]]:
    """Keep full windows and one eligible tail if it reaches new audio."""
    if y.ndim != 1 or sr <= 0:
        raise InvalidAudioError("Windowing requires mono audio and a positive sample rate.")
    window = round(config.window_seconds * sr)
    hop = round(config.hop_seconds * sr)
    minimum = round(config.min_window_seconds * sr)
    if not (0 < hop <= window and 0 < minimum <= window):
        raise InvalidAudioError("Invalid window, hop, or minimum duration.")
    length = min(y.size, round(config.max_duration_seconds * sr))
    if length < minimum:
        raise InvalidAudioError(
            f"Provide at least {config.min_window_seconds:g} seconds of audio for analysis."
        )

    windows = []
    for start in range(0, length - minimum + 1, hop):
        end = min(start + window, length)
        windows.append((start / sr, end / sr, y[start:end]))
        if end == length:
            break
    return windows
