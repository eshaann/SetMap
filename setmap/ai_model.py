"""Inference with the published Essentia MSD-MusiCNN danceability graph."""

from functools import lru_cache
from hashlib import sha256
from math import gcd
from pathlib import Path
from threading import Lock
import json
import os

import numpy as np
from scipy.signal import resample_poly

MODEL_NAME = "danceability-musicnn-msd-2"
MODEL_URL = f"https://essentia.upf.edu/models/classifiers/danceability/{MODEL_NAME}"
MODEL_RATE = 16000
MODEL_BYTES = 3239548
MODEL_SHA256 = "08e9a9f717ceb22026e39a18d0b28cd7052a196ce913a3ff30b99c2f9ac2f0b7"
INPUT_NODE = "model/Placeholder"
OUTPUT_NODE = "model/Sigmoid"
CLASSES = ("danceable", "not_danceable")
_prediction_lock = Lock()


class ModelUnavailable(RuntimeError):
    """The graph, metadata or TensorFlow runtime cannot be loaded."""


class ModelInferenceError(RuntimeError):
    """The model could not produce valid scores."""


def model_directory() -> Path:
    default = Path(__file__).resolve().parents[1] / "models"
    return Path(os.environ.get("SETMAP_MODEL_DIR", default)).expanduser().resolve()


def validate_artifacts(graph: Path, metadata: Path) -> None:
    """Check the exact published graph checksum and declared tensor semantics."""
    try:
        if graph.stat().st_size != MODEL_BYTES or _artifact_identity(graph) != MODEL_SHA256:
            raise ValueError("unexpected graph digest or size")
        manifest = json.loads(metadata.read_text(encoding="utf-8"))
        schema = manifest["schema"]
        model_input = schema["inputs"][0]
        output = next(item for item in schema["outputs"] if item["name"] == OUTPUT_NODE)
        if (
            manifest["name"] != "danceability"
            or manifest["link"] != f"{MODEL_URL}.pb"
            or tuple(manifest["classes"]) != CLASSES
            or manifest["inference"]["sample_rate"] != MODEL_RATE
            or manifest["inference"]["algorithm"] != "TensorflowPredictMusiCNN"
            or model_input["name"] != INPUT_NODE
            or model_input["shape"] != [187, 96]
            or model_input["type"] != "float"
            or output["shape"] != [1, 2]
            or output["type"] != "float"
            or output["op"] != "Sigmoid"
            or output["output_purpose"] != "predictions"
        ):
            raise ValueError("unexpected model metadata")
    except (OSError, ValueError, TypeError, KeyError, IndexError, StopIteration) as exc:
        raise ModelUnavailable(
            "MusiCNN model files are missing or invalid. Run python -m scripts.setup_model."
        ) from exc


@lru_cache(maxsize=4)
def _file_digest(path: Path, size: int, modified_ns: int, changed_ns: int) -> str:
    with path.open("rb") as file:
        digest = sha256()
        while chunk := file.read(65536):
            digest.update(chunk)
    return digest.hexdigest()


def _artifact_identity(path: Path) -> str:
    try:
        stat = path.stat()
        return _file_digest(path, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    except OSError:
        return "missing"


def model_identity() -> str:
    """Content identifier for the graph and metadata, including missing files."""
    folder = model_directory()
    return ":".join(
        [MODEL_NAME, *(_artifact_identity(folder / f"{MODEL_NAME}.{suffix}") for suffix in ("pb", "json"))]
    )


@lru_cache(maxsize=1)
def _load_predictor(folder: Path, identity: str):
    graph = folder / f"{MODEL_NAME}.pb"
    metadata = folder / f"{MODEL_NAME}.json"
    validate_artifacts(graph, metadata)
    try:
        from essentia.standard import TensorflowPredictMusiCNN
    except (ImportError, OSError) as exc:
        raise ModelUnavailable(
            "Essentia TensorFlow is unavailable. Install requirements-ai.txt on Linux or WSL2."
        ) from exc
    try:
        return TensorflowPredictMusiCNN(
            graphFilename=str(graph), input=INPUT_NODE, output=OUTPUT_NODE,
            lastPatchMode="repeat",
        )
    except (RuntimeError, TypeError, ValueError) as exc:
        raise ModelUnavailable("Essentia could not load the MusiCNN graph.") from exc


def model_unavailability_reason() -> str | None:
    """Check that the current artifacts and runtime can load, without inference."""
    with _prediction_lock:
        try:
            _load_predictor(model_directory(), model_identity())
        except ModelUnavailable as exc:
            return str(exc)
    return None


def predict_patches(y: np.ndarray, sr: int) -> np.ndarray:
    """Return verified [patches, classes] sigmoid activations for mono audio."""
    samples = np.asarray(y, dtype=np.float32)
    if samples.ndim != 1 or samples.size == 0 or sr <= 0 or not np.isfinite(samples).all():
        raise ModelInferenceError("MusiCNN needs nonempty, finite mono audio and a positive sample rate.")
    if sr != MODEL_RATE:
        factor = gcd(MODEL_RATE, sr)
        samples = resample_poly(samples, MODEL_RATE // factor, sr // factor)
    samples = np.ascontiguousarray(samples, dtype=np.float32)
    with _prediction_lock:
        predictor = _load_predictor(model_directory(), model_identity())
        try:
            predictions = np.asarray(predictor(samples))
        except (RuntimeError, TypeError, ValueError) as exc:
            raise ModelInferenceError("Essentia could not run MusiCNN inference.") from exc
    if (
        predictions.ndim != 2
        or predictions.shape[0] == 0
        or predictions.shape[1] != len(CLASSES)
        or not np.issubdtype(predictions.dtype, np.floating)
        or not np.isfinite(predictions).all()
        or np.any((predictions < 0) | (predictions > 1))
    ):
        raise ModelInferenceError("MusiCNN returned invalid class activations.")
    return predictions


def mean_danceable_score(predictions: np.ndarray) -> float:
    return float(predictions[:, CLASSES.index("danceable")].mean(dtype=np.float64))


def predict_danceability(y: np.ndarray, sr: int) -> float | None:
    """Average the pretrained danceable class activation across patches."""
    return mean_danceable_score(predict_patches(y, sr))
