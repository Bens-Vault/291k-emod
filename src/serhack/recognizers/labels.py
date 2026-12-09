"""Collapsing a model's native emotion classes onto TARGETS (neutral, happy, angry, sad)."""

from __future__ import annotations

import numpy as np

from serhack.recognizers.base import TARGETS


def map_to_targets(probs: np.ndarray, native_labels: tuple[str, ...], mapping: dict[str, str]) -> tuple[np.ndarray, np.ndarray]:
    """Collapse native probabilities onto TARGETS -> (unnormalised probs4 (N, 4), leftover mass (N,))."""
    probs = np.asarray(probs, dtype=np.float64)
    if probs.ndim != 2 or probs.shape[1] != len(native_labels):
        raise ValueError(f"expected (N, {len(native_labels)}) probabilities, got {probs.shape}")
    missing = set(TARGETS) - set(mapping.values())
    if missing:
        raise ValueError(f"mapping covers no native class for {sorted(missing)}")
    out = np.zeros((probs.shape[0], len(TARGETS)))
    for j, label in enumerate(native_labels):
        target = mapping.get(label)
        if target is not None:
            out[:, TARGETS.index(target)] += probs[:, j]
    other = np.clip(probs.sum(axis=1) - out.sum(axis=1), 0.0, None)
    return out, other


def renormalize(probs4: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    probs4 = np.asarray(probs4, dtype=np.float64)
    return probs4 / np.clip(probs4.sum(axis=1, keepdims=True), eps, None)


def four_class_outputs(probs: np.ndarray, native_labels: tuple[str, ...], mapping: dict[str, str]) -> dict[str, np.ndarray]:
    """Standard output block: renormalised probs4, unnormalised probs4 + ``other``, native ``raw``."""
    unnorm, other = map_to_targets(probs, native_labels, mapping)
    return {
        "probs4": renormalize(unnorm).astype(np.float32),
        "probs4_unnorm": unnorm.astype(np.float32),
        "other": other.astype(np.float32),
        "raw": np.asarray(probs, dtype=np.float32),
    }
