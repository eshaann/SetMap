"""Run genuine model inference on the first 30 seconds of local audio."""

import argparse
from pathlib import Path

from setmap.ai_model import CLASSES, MODEL_NAME, mean_danceable_score, predict_patches


def main() -> None:
    import soundfile as sf

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    args = parser.parse_args()

    with sf.SoundFile(args.audio) as audio:
        sr = audio.samplerate
        y = audio.read(frames=30 * sr, dtype="float32", always_2d=True).mean(axis=1)
    predictions = predict_patches(y, sr)
    print(f"{MODEL_NAME} · output tensor {predictions.shape}")
    for label, score in zip(CLASSES, predictions.mean(axis=0)):
        print(f"{label} mean sigmoid activation = {score:.6f}")
    print(f"SetMap danceability = {mean_danceable_score(predictions):.6f}")


if __name__ == "__main__":
    main()
