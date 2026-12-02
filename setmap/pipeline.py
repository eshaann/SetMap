"""Run the analysis and export its time-aligned results."""

import csv
import hashlib
import io
import json
import math
from collections.abc import Callable
from dataclasses import asdict, fields, replace
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from setmap import ai_model
from setmap.audio import decode_audio, make_windows, probe_duration
from setmap.energy import normalize_energy
from setmap.key_analysis import measure_key, stabilize_keys
from setmap.tempo import measure_tempo, stabilize_tempo
from setmap.schema import AnalysisResult, MAX_SEGMENT_SECONDS, Segment, WindowConfig, WindowFeatures

PIPELINE_VERSION = "3"
_FEATURE_SETTINGS = {
    "bpm": ("bpm_window_seconds", "bpm_hop_seconds"),
    "key": ("key_window_seconds", "key_hop_seconds"),
    "energy": ("energy_window_seconds", "energy_hop_seconds"),
    "danceability": ("ai_window_seconds", "ai_hop_seconds"),
}
_LEGACY_FIELDS = {
    "bpm": ("bpm", "raw_bpm", "bpm_confidence", "bpm_status"),
    "key": ("key", "camelot", "raw_key", "raw_camelot", "key_confidence", "key_status"),
    "energy": ("energy", "smoothed_energy", "raw_rms", "onset_strength"),
}
_ONSET_HOP = 512


class AnalysisError(ValueError):
    """The analysis settings or feature data are invalid."""


def _validate_config(config: WindowConfig) -> None:
    for field in fields(config):
        value = getattr(config, field.name)
        if not math.isfinite(value) or value <= 0:
            raise AnalysisError(f"{field.name} must be positive and finite.")
    if not isinstance(config.sample_rate, int):
        raise AnalysisError("The sample rate must be an integer.")
    if config.max_duration_seconds < config.min_window_seconds:
        raise AnalysisError("The analysis duration cannot be shorter than the minimum clip length.")
    for window_field, hop_field in (("window_seconds", "hop_seconds"), *_FEATURE_SETTINGS.values()):
        window = getattr(config, window_field)
        hop = getattr(config, hop_field)
        if window < config.min_window_seconds or not 0 < round(hop * config.sample_rate) <= round(window * config.sample_rate):
            raise AnalysisError(f"Invalid duration or hop for {window_field}.")
    if config.tempo_min_bpm >= config.tempo_max_bpm:
        raise AnalysisError("The minimum BPM must be below the maximum BPM.")


def analysis_cache_key(
    content_hash: str, config: WindowConfig, model_id: str | None, *, segment: Segment | None = None,
) -> str:
    bounds = (float(segment.start_s), float(segment.end_s)) if segment else None
    payload = [content_hash, asdict(config), PIPELINE_VERSION, model_id, bounds]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _measure(feature: str, samples: np.ndarray, config: WindowConfig) -> dict:
    sr = config.sample_rate
    if feature == "key":
        return measure_key(samples, sr)
    rms = float(np.sqrt(np.dot(samples, samples) / len(samples)))
    has_signal = rms >= 1e-5 and len(samples) >= 2048
    if feature == "danceability":
        return {"raw_rms": rms}
    onset = librosa.onset.onset_strength(y=samples, sr=sr, hop_length=_ONSET_HOP) if has_signal else np.empty(0)
    if feature == "bpm":
        return measure_tempo(onset, sr, _ONSET_HOP, config.tempo_min_bpm, config.tempo_max_bpm)
    return {"raw_rms": rms, "onset_strength": float(np.mean(np.maximum(onset, 0))) if onset.size else 0.0}


def _predict(record: WindowFeatures, samples: np.ndarray, sr: int, result: AnalysisResult) -> None:
    try:
        score = ai_model.predict_danceability(samples, sr)
        if score is None:
            raise ai_model.ModelUnavailable("The model did not produce a danceability score.")
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ai_model.ModelInferenceError("The model produced an invalid danceability score.")
        record.danceability = float(score)
        record.ai_status = "ok"
    except (ai_model.ModelUnavailable, ai_model.ModelInferenceError) as exc:
        unavailable = isinstance(exc, ai_model.ModelUnavailable)
        record.ai_status = "unavailable" if unavailable else "error"
        reason = "Danceability unavailable" if unavailable else "Danceability inference failed"
        warning = f"{reason}. {exc}"
        if warning not in result.warnings:
            result.warnings.append(warning)


def _legacy_projection(
    windows: list[tuple[float, float, np.ndarray]], features: dict[str, list[WindowFeatures]]
) -> list[WindowFeatures]:
    """Retain the old grid as a compatibility view of the native observations."""
    rows = [WindowFeatures(start, end, (start + end) / 2) for start, end, _ in windows]
    for row in rows:
        for name, columns in _LEGACY_FIELDS.items():
            candidates = (obs for obs in features[name] if obs.start_s <= row.center_s < obs.end_s)
            nearest = min(candidates, key=lambda obs: abs(obs.center_s - row.center_s), default=None)
            if nearest is not None:
                for column in columns:
                    setattr(row, column, getattr(nearest, column))

    # Keep each AI result on at most one legacy row. Native events remain available
    # even when a coarse legacy grid has fewer rows than AI observations.
    available = set(range(len(rows)))
    for obs in features["danceability"]:
        if obs.ai_status == "not_run":
            continue
        covering = (index for index in available if rows[index].start_s <= obs.center_s < rows[index].end_s)
        index = min(covering, key=lambda i: (abs(rows[i].center_s - obs.center_s), i), default=None)
        if index is not None:
            rows[index].ai_status = obs.ai_status
            rows[index].danceability = obs.danceability
            available.remove(index)
    if features["danceability"] and all(obs.ai_status == "unavailable" for obs in features["danceability"]):
        for row in rows:
            row.ai_status = "unavailable"
    return rows


def analyze_file(
    path: Path, config: WindowConfig, use_ai: bool = True, *, segment: Segment | None = None,
) -> AnalysisResult:
    result, _ = analyze_with_playback(path, config, use_ai, segment=segment)
    return result


def analyze_with_playback(
    path: Path,
    config: WindowConfig,
    use_ai: bool = True,
    *,
    progress: Callable[[int, int], None] | None = None,
    segment: Segment | None = None,
    source_duration_s: float | None = None,
    content_hash: str | None = None,
) -> tuple[AnalysisResult, bytes]:
    """Analyze decoded PCM on a relative grid, then publish recording timestamps."""
    _validate_config(config)
    if content_hash is None:
        with path.open("rb") as source:
            content_hash = hashlib.file_digest(source, "sha256").hexdigest()
    model_id = ai_model.model_identity() if use_ai else None
    duration = source_duration_s if source_duration_s is not None else probe_duration(path)
    if duration is not None and (not math.isfinite(duration) or duration <= 0):
        raise AnalysisError("The source duration must be positive and finite.")
    start = segment.start_s if segment else 0.0
    limit = segment.duration_s if segment else config.max_duration_seconds
    if segment is not None:
        if limit > MAX_SEGMENT_SECONDS + 1e-6:
            raise AnalysisError("A selected segment cannot exceed 30 minutes.")
        if duration is not None and segment.end_s > duration + 1e-6:
            raise AnalysisError("The selected segment extends beyond the recording.")
    audio = decode_audio(path, config.sample_rate, start_seconds=start, max_duration_seconds=limit)
    analyzed_duration = len(audio) / config.sample_rate
    window_config = replace(config, max_duration_seconds=limit)
    windows = make_windows(audio, config.sample_rate, window_config)
    result = AnalysisResult(
        source_name=path.name,
        duration_s=max(duration or 0.0, start + analyzed_duration),
        analyzed_duration_s=analyzed_duration,
        config=config,
        windows=[],
        model_name=ai_model.MODEL_NAME if use_ai else None,
        cache_key=analysis_cache_key(content_hash, config, model_id, segment=segment),
        segment_start_s=start,
    )
    if duration is None:
        result.warnings.append("Source duration is unavailable. The duration shown covers decoded audio.")

    native_windows = {}
    for feature, (window_field, hop_field) in _FEATURE_SETTINGS.items():
        feature_config = replace(
            window_config, window_seconds=getattr(config, window_field), hop_seconds=getattr(config, hop_field)
        )
        native_windows[feature] = make_windows(audio, config.sample_rate, feature_config)
    total = sum(map(len, native_windows.values()))
    done = 0
    if progress:
        progress(done, total)

    for feature, observations in native_windows.items():
        records = []
        unavailable = False
        attempted = False
        for start, end, samples in observations:
            measured = _measure(feature, samples, config) if feature != "danceability" or use_ai else {}
            record = WindowFeatures(start, end, (start + end) / 2, **measured)
            if feature == "danceability" and use_ai:
                if unavailable:
                    record.ai_status = "unavailable"
                elif record.raw_rms >= 1e-5:
                    attempted = True
                    _predict(record, samples, config.sample_rate, result)
                    unavailable = record.ai_status == "unavailable"
            records.append(record)
            done += 1
            if progress:
                progress(done, total)
        if feature == "danceability" and use_ai and not attempted:
            reason = ai_model.model_unavailability_reason()
            unavailable = reason is not None
            result.warnings.append(
                f"Danceability unavailable. {reason}" if unavailable else "Danceability was skipped for silent audio."
            )
        if unavailable:
            for record in records:
                if record.ai_status == "not_run":
                    record.ai_status = "unavailable"
        result.feature_windows[feature] = records

    stabilize_tempo(result.feature_windows["bpm"])
    stabilize_keys(result.feature_windows["key"])
    normalize_energy(result.feature_windows["energy"])
    result.windows = _legacy_projection(windows, result.feature_windows)
    if segment is not None:
        for records in (result.windows, *result.feature_windows.values()):
            for row in records:
                row.start_s = segment.to_absolute(row.start_s)
                row.center_s = segment.to_absolute(row.center_s)
                row.end_s = segment.to_absolute(row.end_s)

    playback = io.BytesIO()
    sf.write(playback, audio, config.sample_rate, format="WAV", subtype="PCM_16")
    return result, playback.getvalue()


def analysis_json(result: AnalysisResult, **collections: list[dict]) -> str:
    return json.dumps(
        {**asdict(result), "segment_end_s": result.segment_end_s, **collections},
        indent=2, allow_nan=False,
    )


def windows_csv(result: AnalysisResult) -> str:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=[field.name for field in fields(WindowFeatures)])
    writer.writeheader()
    writer.writerows(asdict(record) for record in result.windows)
    return buffer.getvalue()


def feature_windows_csv(result: AnalysisResult) -> str:
    """Export one row per native feature observation, with its actual bounds."""
    buffer = io.StringIO(newline="")
    columns = ["feature", *(field.name for field in fields(WindowFeatures))]
    writer = csv.DictWriter(buffer, fieldnames=columns)
    writer.writeheader()
    for name, records in result.feature_windows.items():
        writer.writerows({"feature": name, **asdict(record)} for record in records)
    return buffer.getvalue()
