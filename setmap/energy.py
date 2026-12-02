"""Within-recording energy and its centered one-minute trend."""

import numpy as np

from setmap.schema import WindowFeatures


def normalize_energy(records: list[WindowFeatures]) -> None:
    """Blend scaled RMS and onset activity and average nearby observations.

    The trend averages centers within 30 seconds on either side, using only the
    observations available at edges. It adds neither time padding nor new samples.
    """
    if not records:
        return
    rms = np.array([record.raw_rms or 0.0 for record in records])
    onset = np.array([record.onset_strength or 0.0 for record in records])
    blended = np.zeros(len(records))
    weight_total = 0.0
    for values, weight in ((rms, 0.8), (onset, 0.2)):
        low, high = np.percentile(values, [5, 95])
        if high - low > 1e-9:
            blended += weight * np.clip((values - low) / (high - low), 0, 1)
            weight_total += weight
    if weight_total:
        blended /= weight_total

    centers = np.array([record.center_s for record in records])
    for index, record in enumerate(records):
        record.energy = float(blended[index])
        record.smoothed_energy = float(blended[np.abs(centers - record.center_s) <= 30].mean())
