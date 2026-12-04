"""Temporal-shift utilities for 15-step satellite image sequences."""
from __future__ import annotations

import numpy as np


def shift_sequence(sequence: np.ndarray, shift: int, *, time_axis: int = 0) -> np.ndarray:
    """Shift a sequence with edge replication, matching the study protocol.

    Positive shifts repeat the first frame; negative shifts repeat the last.
    The input is not modified. ``abs(shift)`` must be smaller than sequence length.
    """
    values = np.asarray(sequence)
    if values.ndim == 0:
        raise ValueError("sequence must have a time axis")
    if not isinstance(time_axis, (int, np.integer)):
        raise ValueError("time_axis must be an integer")
    axis = int(time_axis)
    if axis < 0:
        axis += values.ndim
    if not 0 <= axis < values.ndim:
        raise ValueError("time_axis is out of bounds")
    if not isinstance(shift, (int, np.integer)):
        raise ValueError("shift must be an integer")
    length = values.shape[axis]
    if length == 0:
        raise ValueError("sequence cannot be empty")
    if abs(shift) >= length:
        raise ValueError("absolute shift must be smaller than sequence length")
    indices = np.clip(np.arange(length) - int(shift), 0, length - 1)
    return np.take(values, indices, axis=axis)


def paired_bootstrap_ci(
    differences: np.ndarray,
    *,
    n_resamples: int = 2_000,
    seed: int = 42,
    confidence: float = 0.95,
) -> tuple[float, float, float]:
    """Return mean paired difference and percentile bootstrap confidence bounds.

    Resampling is across paired examples, preserving pairing between models.
    This captures sample variability, not training-seed variability.
    """
    values = np.asarray(differences, dtype=float).reshape(-1)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("differences must be a non-empty finite array")
    if n_resamples < 1:
        raise ValueError("n_resamples must be positive")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, values.size, size=(n_resamples, values.size))
    means = values[indices].mean(axis=1)
    alpha = (1 - confidence) / 2
    low, high = np.quantile(means, [alpha, 1 - alpha])
    return float(values.mean()), float(low), float(high)
