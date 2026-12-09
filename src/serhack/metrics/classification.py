"""Classification metrics. Convention: WA = overall accuracy, UA = mean per-class recall."""

from __future__ import annotations

import numpy as np
import pandas as pd


def confusion(y_true, y_pred, labels) -> pd.DataFrame:
    """Counts with rows = true label, columns = predicted label."""
    idx = {lab: i for i, lab in enumerate(labels)}
    m = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true, y_pred):
        m[idx[t], idx[p]] += 1
    return pd.DataFrame(m, index=pd.Index(labels, name="true"), columns=pd.Index(labels, name="pred"))


def wa(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.mean(y_true == y_pred)) if y_true.size else float("nan")


def ua(y_true, y_pred, labels=None) -> float:
    """Mean recall over the classes present in ``y_true`` (or over ``labels`` if given)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    labels = labels if labels is not None else np.unique(y_true)
    recalls = [np.mean(y_pred[y_true == c] == c) for c in labels if np.any(y_true == c)]
    return float(np.mean(recalls)) if recalls else float("nan")


def per_class_recall(y_true, y_pred, labels) -> dict[str, float]:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return {c: float(np.mean(y_pred[y_true == c] == c)) if np.any(y_true == c) else float("nan") for c in labels}


def ece(probs, y_idx, n_bins: int = 15) -> float:
    """Expected calibration error of top-1 confidence vs accuracy (equal-width bins)."""
    probs, y_idx = np.asarray(probs, dtype=float), np.asarray(y_idx)
    if len(y_idx) == 0:
        return float("nan")
    conf, pred = probs.max(axis=1), probs.argmax(axis=1)
    correct = (pred == y_idx).astype(float)
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def kl_divergence(q, p, eps: float = 1e-8) -> np.ndarray:
    """Row-wise KL(q || p) in nats."""
    q, p = np.asarray(q, dtype=float), np.clip(np.asarray(p, dtype=float), eps, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(q > 0, q * (np.log(np.clip(q, eps, None)) - np.log(p)), 0.0)
    return terms.sum(axis=1)


def cohen_kappa(a, b, labels) -> float:
    m = confusion(a, b, labels).to_numpy().astype(float)
    n = m.sum()
    if n == 0:
        return float("nan")
    po = np.trace(m) / n
    pe = float((m.sum(0) * m.sum(1)).sum()) / n**2
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")
