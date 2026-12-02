"""Pretrained MSD-MusiCNN embeddings and set-local similarity."""

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from math import gcd
from pathlib import Path
from threading import Lock

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from setmap.ai_model import MODEL_RATE, ModelInferenceError, ModelUnavailable, model_directory

NAME = "msd-musicnn-1"
URL = f"https://essentia.upf.edu/models/feature-extractors/musicnn/{NAME}.pb"
DIGEST = "cdea0722bcee7f731286843f2233e3aa69887bb5c3e2dce011eff55f38d04f3e"
SIZE = 3197999
DIMENSIONS = 200
OUTPUT = "model/dense/BiasAdd"
WINDOW_S = 30
MINIMUM_S = 3
_lock = Lock()


@dataclass(frozen=True)
class Similarity:
    timestamps: tuple[float, ...]
    embeddings: tuple[tuple[float, ...], ...]
    coordinates: tuple[tuple[float, float], ...]
    cosine: tuple[tuple[float, ...], ...]
    adjacent: tuple[float, ...]
    model: str = NAME


@lru_cache(maxsize=4)
def _identity(path: Path, modified_ns: int, changed_ns: int, size: int) -> str:
    return sha256(path.read_bytes()).hexdigest() if size == SIZE else "invalid"


def model_identity() -> str:
    path = model_directory() / f"{NAME}.pb"
    try:
        stat = path.stat()
        return _identity(path, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size)
    except OSError:
        return "missing"


@lru_cache(maxsize=1)
def _predictor(path: Path, identity: str):
    if identity != DIGEST:
        raise ModelUnavailable("Install the verified embedding weights with python -m scripts.setup_embeddings.")
    try:
        from essentia.standard import TensorflowPredictMusiCNN

        return TensorflowPredictMusiCNN(
            graphFilename=str(path), input="model/Placeholder", output=OUTPUT, lastPatchMode="repeat",
        )
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        raise ModelUnavailable("The Essentia TensorFlow embedding runtime could not load.") from exc


def calculate_similarity(timestamps: list[float], embeddings: np.ndarray) -> Similarity:
    samples = np.asarray(embeddings, dtype=np.float64)
    if samples.shape != (len(timestamps), DIMENSIONS) or not len(samples) or not np.isfinite(samples).all():
        raise ModelInferenceError("Expected finite 200-dimensional embeddings for every timestamp.")
    times = np.asarray(timestamps, dtype=float)
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ModelInferenceError("Embedding timestamps must be finite and strictly increasing.")
    # Scale before L2 normalization to avoid overflow and underflow.
    scales = np.max(np.abs(samples), axis=1)
    if np.any(scales == 0):
        raise ModelInferenceError("A music embedding was empty.")
    scaled = samples / scales[:, None]
    normed = scaled / np.linalg.norm(scaled, axis=1, keepdims=True)
    cosine = np.clip(normed @ normed.T, -1.0, 1.0)
    centered = normed - normed.mean(axis=0)
    u, singular, axes = np.linalg.svd(centered, full_matrices=False)
    coordinates = np.zeros((len(samples), 2))
    for column in range(min(2, len(singular))):
        if singular[column] > 1e-12:
            direction = np.sign(axes[column, np.argmax(np.abs(axes[column]))])
            coordinates[:, column] = u[:, column] * singular[column] * direction
    return Similarity(
        tuple(timestamps), tuple(map(tuple, samples.tolist())), tuple(map(tuple, coordinates.tolist())),
        tuple(map(tuple, cosine.tolist())), tuple(np.diag(cosine, k=1).tolist()),
    )


def analyze_similarity(playback: bytes, start_s: float = 0.0) -> Similarity | None:
    """Average pretrained patch embeddings over nonoverlapping spans of up to 30 s."""
    identity = model_identity()
    with _lock:
        predictor = _predictor(model_directory() / f"{NAME}.pb", identity)
    samples, rate = sf.read(BytesIO(playback), dtype="float32", always_2d=True)
    audio = samples.mean(axis=1) if samples.shape[1] > 1 else samples[:, 0]
    times, rows = [], []
    for first in range(0, len(audio), WINDOW_S * rate):
        chunk = audio[first:first + WINDOW_S * rate]
        if len(chunk) < MINIMUM_S * rate or np.max(np.abs(chunk)) < 1e-5:
            continue
        length = len(chunk)
        if rate != MODEL_RATE:
            factor = gcd(MODEL_RATE, rate)
            chunk = resample_poly(chunk, MODEL_RATE // factor, rate // factor)
        with _lock:
            try:
                patches = np.asarray(predictor(np.ascontiguousarray(chunk, dtype=np.float32)))
            except (RuntimeError, TypeError, ValueError) as exc:
                raise ModelInferenceError("Essentia could not extract music embeddings.") from exc
        if patches.ndim != 2 or patches.shape[1] != DIMENSIONS or not len(patches) or not np.isfinite(patches).all():
            raise ModelInferenceError("The embedding model returned an invalid tensor.")
        times.append(start_s + (first + length / 2) / rate)
        rows.append(patches.mean(axis=0, dtype=np.float64))
    return calculate_similarity(times, np.asarray(rows)) if rows else None
