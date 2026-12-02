from pathlib import Path

import numpy as np
import pytest

from setmap.ai_model import ModelInferenceError, ModelUnavailable
from setmap.similarity import DIMENSIONS, analyze_similarity, calculate_similarity, model_identity, DIGEST


def test_similarity_projection_symmetry_and_extreme_values():
    vectors = np.zeros((3, DIMENSIONS))
    vectors[0, 0] = 1e300
    vectors[1, 0] = 1e-300
    vectors[2, 1] = 1
    result = calculate_similarity([1200.25, 1230.25, 1260.25], vectors)
    assert result.timestamps[0] == 1200.25
    matrix = np.asarray(result.cosine)
    assert np.allclose(matrix, matrix.T)
    assert np.allclose(matrix[0], [1, 1, 0])
    assert result.adjacent == (1, 0)
    assert np.asarray(result.coordinates).shape == (3, 2)


def test_similarity_small_degenerate_and_invalid_inputs():
    result = calculate_similarity([30], np.ones((1, DIMENSIONS)))
    assert result.coordinates == ((0, 0),)
    with pytest.raises(ModelInferenceError, match="empty"):
        calculate_similarity([1], np.zeros((1, DIMENSIONS)))
    with pytest.raises(ModelInferenceError, match="strictly increasing"):
        calculate_similarity([1, 1], np.ones((2, DIMENSIONS)))
    with pytest.raises(ModelInferenceError, match="200-dimensional"):
        calculate_similarity([1], np.ones((1, 2)))


def test_real_embedding_model_when_installed(demo_wave: Path):
    if model_identity() != DIGEST:
        pytest.skip("Official MSD-MusiCNN weights are not installed.")
    try:
        result = analyze_similarity(demo_wave.read_bytes(), 1200.25)
    except ModelUnavailable as exc:
        pytest.skip(str(exc))
    assert result is not None
    assert len(result.embeddings[0]) == DIMENSIONS
    assert result.timestamps[0] > 1200.25
    assert np.std(result.embeddings[0]) > 0
