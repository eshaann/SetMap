"""Generate a deterministic original instrumental for exercising SetMap."""

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf


def make_demo_audio(path: Path, duration: float = 600.0, sample_rate: int = 22050) -> None:
    """Write three equally long regions with different intensity and harmony."""
    if not np.isfinite(duration) or not 0 < duration <= 1800:
        raise ValueError("Duration must be between 0 and 1800 seconds.")
    total_samples = round(duration * sample_rate)
    rng = np.random.default_rng(7)
    tempos = (120, 128, 134)
    chord_progressions = (
        ((48, 52, 55), (53, 57, 60), (55, 59, 62), (48, 52, 55)),
        ((45, 48, 52), (48, 52, 55), (50, 53, 57), (45, 48, 52)),
        ((43, 47, 50), (48, 52, 55), (50, 54, 57), (43, 47, 50)),
    )
    with sf.SoundFile(path, mode="w", samplerate=sample_rate, channels=1, subtype="PCM_16") as output:
        for region, (tempo, chords, gain) in enumerate(
            zip(tempos, chord_progressions, (0.25, 0.55, 0.95))
        ):
            samples = (region + 1) * total_samples // 3 - region * total_samples // 3
            for start in range(0, samples, sample_rate):
                t = np.arange(start, min(start + sample_rate, samples)) / sample_rate
                beats = t * tempo / 60
                phase = np.remainder(beats, 1) * 60 / tempo
                kick = 0.45 * np.sin(2 * np.pi * (48 * phase + 2 * (1 - np.exp(-75 * phase))))
                kick *= np.exp(-26 * phase) * np.minimum(phase * 400, 1)
                hat_phase = np.remainder(beats * 2, 1) * 30 / tempo
                hat = 0.11 * rng.uniform(-1, 1, t.size) * np.exp(-125 * hat_phase)
                chord_indices = beats.astype(int) // 8 % len(chords)
                synth = np.zeros_like(t)
                for index, chord in enumerate(chords):
                    mask = chord_indices == index
                    for note in chord:
                        frequency = 440 * 2 ** ((note - 69) / 12)
                        synth[mask] += 0.07 * np.sin(2 * np.pi * frequency * t[mask])
                    bass = 440 * 2 ** ((chord[0] - 12 - 69) / 12)
                    synth[mask] += 0.18 * np.sin(2 * np.pi * bass * t[mask])
                envelope = np.minimum(phase * 30, 1) * np.exp(-3 * phase)
                fade = np.minimum(np.minimum(t, samples / sample_rate - t) * 25, 1)
                output.write(gain * fade * (kick + hat + envelope * synth))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path, default=Path("demo.wav"))
    parser.add_argument("--duration", type=float, default=600, help="Length in seconds (default 600)")
    args = parser.parse_args()
    try:
        make_demo_audio(args.output, args.duration)
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
