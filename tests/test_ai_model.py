"""Offline checks for the model adapter. Synthetic predictions are test doubles."""

import numpy as np
import pytest

from setmap import ai_model


def test_missing_artifacts_are_unavailable(tmp_path, monkeypatch):
    monkeypatch.setenv("SETMAP_MODEL_DIR", str(tmp_path))
    assert ai_model.model_identity().endswith(":missing:missing")
    with pytest.raises(ai_model.ModelUnavailable, match="setup_model"):
        ai_model.predict_danceability(np.zeros(16000), 16000)


def test_corrupted_graph_is_unavailable(tmp_path, monkeypatch):
    monkeypatch.setenv("SETMAP_MODEL_DIR", str(tmp_path))
    graph = tmp_path / f"{ai_model.MODEL_NAME}.pb"
    with graph.open("wb") as f:
        f.truncate(ai_model.MODEL_BYTES)
    assert not ai_model.model_identity().endswith(":missing:missing")
    with pytest.raises(ai_model.ModelUnavailable):
        ai_model.predict_danceability(np.zeros(16000), 16000)


def test_resampling_and_danceable_class_aggregation(monkeypatch):
    def fake_predictor(samples):
        assert samples.dtype == np.float32
        assert samples.shape == (16000,)
        return np.array([[0.3, 0.7], [0.9, 0.1]], dtype=np.float32)

    monkeypatch.setattr(ai_model, "_load_predictor", lambda *_: fake_predictor)
    assert ai_model.predict_danceability(np.zeros(22050), 22050) == pytest.approx(0.6)


@pytest.mark.parametrize("invalid", [
    np.array([0.1, 0.9]),
    np.array([[0.4, np.nan]]),
    np.array([[1.1, 0.5]]),
    np.array([[0.8, 0.1, 0.1]]),
])
def test_invalid_model_output_is_an_error(monkeypatch, invalid):
    monkeypatch.setattr(ai_model, "_load_predictor", lambda *_: lambda samples: invalid)
    with pytest.raises(ai_model.ModelInferenceError, match="invalid class activations"):
        ai_model.predict_danceability(np.zeros(16000), 16000)


def test_mean_uses_unmodified_danceable_sigmoid_activations():
    # Sigmoid outputs are independent and need not add to one.
    activations = np.array([[0.999, 0.950], [0.995, 0.050]])
    assert ai_model.mean_danceable_score(activations) == pytest.approx(0.997)
