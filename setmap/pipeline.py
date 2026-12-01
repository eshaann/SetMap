"""Run the analysis and export its time-aligned results."""

import csv
import hashlib
import io
import json
import math
from collections.abc import Callable
from dataclasses import asdict, fields
from pathlib import Path

import numpy as np
import soundfile as sf

from setmap import ai_model
from setmap.audio import InvalidAudioError, decode_audio, make_windows, probe_duration
from setmap.features import extract_dsp_features
from setmap.schema import AnalysisResult, WindowConfig, WindowFeatures

PIPELINE_VERSION = "1"


class AnalysisError(ValueError):
    """The analysis settings or feature data are invalid."""


def _validate_config(config: WindowConfig) -> None:
    for field in fields(config):
        value = getattr(config, field.name)
        if not math.isfinite(value) or value <= 0:
            raise AnalysisError(f"{field.name} must be positive and finite.")
    if not isinstance(config.sample_rate, int):
        raise AnalysisError("The sample rate must be an integer.")
    if not config.min_window_seconds <= config.window_seconds <= config.max_duration_seconds:
        raise AnalysisError("The minimum, window, and analysis durations must be in increasing order.")
    if config.hop_seconds > config.window_seconds:
        raise AnalysisError("The hop cannot exceed the window duration.")
    if config.tempo_min_bpm >= config.tempo_max_bpm:
        raise AnalysisError("The minimum BPM must be below the maximum BPM.")


def analysis_cache_key(content_hash: str, config: WindowConfig, model_id: str | None) -> str:
    payload = [content_hash, asdict(config), PIPELINE_VERSION, model_id]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _relative_energy(records: list[WindowFeatures]) -> None:
    rms = np.array([record.raw_rms or 0.0 for record in records])
    onset = np.array([record.onset_strength or 0.0 for record in records])
    proxies = []
    for values, weight in ((rms, 0.8), (onset, 0.2)):
        low, high = np.percentile(values, [5, 95])
        if high - low > 1e-9:
            proxies.append((np.clip((values - low) / (high - low), 0, 1), weight))
    for index, record in enumerate(records):
        record.energy = float(sum(values[index] * weight for values, weight in proxies)
                              / sum(weight for _, weight in proxies)) if proxies else 0.0


def _stabilize_bpm(records: list[WindowFeatures]) -> bool:
    original = [record.bpm for record in records]
    changed = False
    for index in range(1, len(records) - 1):
        before, current, after = original[index - 1:index + 2]
        if before is None or current is None or after is None:
            continue
        if abs(before - after) <= 2 and max(before, current, after) - min(before, current, after) <= 8:
            smoothed = sorted((before, current, after))[1]
            if smoothed != current:
                records[index].bpm = smoothed
                changed = True
    return changed


def analyze_file(path: Path, config: WindowConfig, use_ai: bool = True) -> AnalysisResult:
    result, _ = analyze_with_playback(path, config, use_ai)
    return result


def analyze_with_playback(
    path: Path,
    config: WindowConfig,
    use_ai: bool = True,
    *,
    progress: Callable[[int, int], None] | None = None,
) -> tuple[AnalysisResult, bytes]:
    _validate_config(config)
    with path.open("rb") as source:
        content_hash = hashlib.file_digest(source, "sha256").hexdigest()
    model_id = ai_model.model_identity() if use_ai else None
    duration = probe_duration(path)
    audio = decode_audio(path, config.sample_rate, max_duration_seconds=config.max_duration_seconds)
    analyzed_duration = len(audio) / config.sample_rate
    windows = make_windows(audio, config.sample_rate, config)
    if not windows:
        raise InvalidAudioError(f"Audio must be at least {config.min_window_seconds:g} seconds long.")
    result = AnalysisResult(
        source_name=path.name,
        duration_s=max(duration or analyzed_duration, analyzed_duration),
        analyzed_duration_s=analyzed_duration,
        config=config,
        windows=[],
        model_name=ai_model.MODEL_NAME if use_ai else None,
        cache_key=analysis_cache_key(content_hash, config, model_id),
    )
    if duration is None:
        result.warnings.append("Source duration is unavailable. The duration shown covers decoded audio.")
    if progress:
        progress(0, len(windows))

    unavailable = False
    has_signal = np.any(np.abs(audio) > 1e-5)
    if use_ai and not has_signal:
        reason = ai_model.model_unavailability_reason()
        if reason:
            unavailable = True
            result.warnings.append(f"Danceability unavailable. {reason}")
        else:
            result.warnings.append("Danceability was skipped for silent audio.")
    ai_stride = max(1, math.ceil(30 / config.hop_seconds))
    for index, (start, end, samples) in enumerate(windows):
        dsp = extract_dsp_features(
            samples, config.sample_rate, start, end,
            tempo_min_bpm=config.tempo_min_bpm, tempo_max_bpm=config.tempo_max_bpm,
        )
        dsp = {key: (float(value) if math.isfinite(value) else None)
               if isinstance(value, (float, np.floating, np.integer)) else value
               for key, value in dsp.items()}
        record = WindowFeatures(start, end, (start + end) / 2, **dsp)
        if use_ai and unavailable:
            record.ai_status = "unavailable"
        elif use_ai and index % ai_stride == 0:
            if dsp["raw_rms"] is None or dsp["raw_rms"] < 1e-5:
                record.ai_status = "not_run"
            else:
                try:
                    score = ai_model.predict_danceability(samples, config.sample_rate)
                    if score is None:
                        raise ai_model.ModelUnavailable("The model did not produce a danceability score.")
                    if not math.isfinite(score) or not 0 <= score <= 1:
                        raise ai_model.ModelInferenceError("The model produced an invalid danceability score.")
                    record.danceability = float(score)
                    record.ai_status = "ok"
                except ai_model.ModelUnavailable as exc:
                    unavailable = True
                    record.ai_status = "unavailable"
                    result.warnings.append(f"Danceability unavailable. {exc}")
                except ai_model.ModelInferenceError as exc:
                    record.ai_status = "error"
                    warning = f"Danceability inference failed. {exc}"
                    if warning not in result.warnings:
                        result.warnings.append(warning)
        result.windows.append(record)
        if progress:
            progress(index + 1, len(windows))

    if unavailable:
        for record in result.windows:
            if record.ai_status == "not_run":
                record.ai_status = "unavailable"
    if _stabilize_bpm(result.windows):
        result.warnings.append("A three-window median smoothed isolated, small BPM fluctuations.")
    _relative_energy(result.windows)
    playback = io.BytesIO()
    sf.write(playback, audio, config.sample_rate, format="WAV", subtype="PCM_16")
    return result, playback.getvalue()


def analysis_json(result: AnalysisResult) -> str:
    return json.dumps(asdict(result), indent=2, allow_nan=False)


def windows_csv(result: AnalysisResult) -> str:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=[field.name for field in fields(WindowFeatures)])
    writer.writeheader()
    writer.writerows(asdict(record) for record in result.windows)
    return buffer.getvalue()
