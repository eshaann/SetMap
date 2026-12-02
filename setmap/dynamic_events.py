"""Find sustained intensity reductions and their rhythmic returns."""

import numpy as np
from scipy.ndimage import median_filter

from setmap.event_schema import EventConfig, SetEvent, StructuralFeatures

_CONTEXT_S = 45.0
_MEDIAN_S = 5.0
_MIN_ACTIVE_RMS = 3e-4
_ABRUPT_SHARE = 0.65
_METRICS = ("rms", "low_rms", "onset")


def _frame_count(seconds: float, hop: float) -> int:
    return max(1, round(seconds / hop))


def _positive_contrast(higher: np.ndarray, lower: np.ndarray, floor: np.ndarray) -> np.ndarray:
    usable = higher > floor
    return np.clip(np.divide(
        higher - lower, higher, out=np.zeros_like(higher), where=usable,
    ), 0.0, 1.0)


def _evidence(scores: np.ndarray, label: str, supported: np.ndarray) -> dict[str, float | int]:
    return {
        **{f"{name}_{label}": float(score) for name, score in zip(_METRICS, scores, strict=True)},
        "supporting_features": int(np.count_nonzero(supported)),
    }


def _find_rebound(
    features: StructuralFeatures,
    measurements: np.ndarray,
    floor: np.ndarray,
    first: int,
    end: int,
    config: EventConfig,
) -> SetEvent | None:
    """Use median evidence on both sides of a nearby potential drop."""
    hop = features.hop_s
    half_hop = hop / 2
    radius = _frame_count(2.0, hop)
    support = max(3, _frame_count(4.0, hop))
    step = min(support, _frame_count(max(2.0, features.window_s), hop))
    minimum_side = max(2, _frame_count(2.0, hop))
    minimum_recovered = max(3, _frame_count(3.0, hop))
    threshold = float(np.clip(config.drop_prominence + 0.20 * (0.5 - config.sensitivity), 0.05, 0.95))
    best = None
    for index in range(max(first + minimum_side, end - radius), min(len(measurements), end + radius + 1)):
        before = measurements[max(first, index - support):index]
        after = measurements[index:index + support]
        if len(before) < minimum_side or len(after) < support:
            continue
        pre, post = np.median(before, axis=0), np.median(after, axis=0)
        gains = _positive_contrast(post, pre, floor)
        local = measurements[max(first, index - step):index + step + 1]
        # Compare across one feature window so overlapping extraction windows
        # can spread a real step without turning a sustained ramp into a drop.
        local_rise = np.max(local[step:] - local[:-step], axis=0)
        abrupt = local_rise >= _ABRUPT_SHARE * (post - pre)
        supported = (gains >= threshold) & abrupt
        if np.count_nonzero(supported) < 2 or not supported[1:].any():
            continue
        # The rebound must persist across the post window; a loud impulse cannot
        # supply sufficient median evidence or meet the near-term activity check.
        if np.count_nonzero(np.any(after[:, supported] >= 0.75 * post[supported], axis=1)) < minimum_recovered:
            continue
        confidence = float(np.clip(0.75 * gains[supported].mean() + 0.25 * supported.mean(), 0, 1))
        priority = (confidence, -abs(index - end))
        if best is None or priority > best[0]:
            best = priority, index, gains, supported
    if best is None:
        return None
    (confidence, _), index, gains, supported = best
    timestamp = float(np.clip(features.times[index] - half_hop, 0, features.duration_s))
    return SetEvent(
        "drop", timestamp,
        max(0.0, timestamp - features.window_s), min(features.duration_s, timestamp + features.window_s),
        confidence,
        {"preceding_breakdown_s": float((end - first) * hop),
         **_evidence(gains, "increase", supported)},
        "Sustained intensity returns after a breakdown",
    )


def detect_dynamic_events(features: StructuralFeatures, config: EventConfig) -> list[SetEvent]:
    """Identify bracketed reductions and supported rebounds using local comparisons."""
    series = (features.rms, features.low_rms, features.onset)
    if len(features.times) < 5 or features.hop_s <= 0 or not np.isfinite(features.hop_s):
        return []
    if any(channel.shape != features.times.shape or not np.isfinite(channel).all() for channel in series):
        return []
    measurements = np.column_stack(series)
    active = np.percentile(measurements, 90, axis=0)
    if active[0] < _MIN_ACTIVE_RMS:
        return []

    hop = features.hop_s
    extent = _frame_count(_CONTEXT_S, hop)
    half_hop = hop / 2
    # An odd temporal median removes a single energetic frame from the reference.
    median_size = _frame_count(_MEDIAN_S, hop) // 2 * 2 + 1
    smooth = median_filter(measurements, size=(median_size, 1), mode="nearest")
    floor = np.maximum(0.08 * active, [1e-5, 0.03 * active[0], 1e-8])
    threshold = 0.35 + 0.30 * (0.5 - config.sensitivity)
    reductions = np.zeros_like(smooth)
    context_gap = max(1, _frame_count(2.0, hop))
    for index in range(context_gap, len(smooth) - context_gap):
        past = smooth[max(0, index - extent):index - context_gap + 1]
        future = smooth[index + context_gap:index + extent + 1]
        reference = np.minimum(past.max(axis=0), future.max(axis=0))
        reductions[index] = _positive_contrast(reference, smooth[index], floor)

    support = reductions >= threshold
    low = (support.sum(axis=1) >= 2) & np.any(support[:, 1:], axis=1)
    # Join single-frame holes in an otherwise continuous decline.
    low[1:-1] |= low[:-2] & low[2:]
    boundaries = np.flatnonzero(np.diff(np.r_[False, low, False]))
    events = []
    for first, end in zip(boundaries[::2], boundaries[1::2], strict=True):
        start = max(0.0, float(features.times[first] - half_hop))
        stop = min(features.duration_s, float(features.times[end - 1] + half_hop))
        if stop - start + 1e-9 < config.min_breakdown_s:
            continue
        regional = np.median(reductions[first:end], axis=0)
        supported = regional >= threshold
        if np.count_nonzero(supported) < 2:
            continue
        confidence = float(np.clip(0.75 * regional[supported].mean() + 0.25 * supported.mean(), 0, 1))
        events.append(SetEvent(
            "breakdown", start, start, stop, confidence,
            {"duration_s": stop - start, **_evidence(regional, "reduction", supported)},
            "Sustained reduction in intensity compared with surrounding sections",
        ))
        rebound = _find_rebound(features, measurements, floor, first, end, config)
        if rebound is not None:
            events.append(rebound)
    return events
