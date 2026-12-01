"""Deterministic WAV inputs for integration tests."""

from pathlib import Path

import pytest

from scripts.make_demo_audio import make_demo_audio


@pytest.fixture(scope="session")
def demo_wave(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("audio") / "demo.wav"
    make_demo_audio(path, duration=45)
    return path
