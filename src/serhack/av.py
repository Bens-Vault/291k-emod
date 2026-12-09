"""Coarse arousal / valence axes from 4-class judge probabilities (neutral, happy, angry, sad).

  arousal  = p(angry) + p(happy)                      probability of a high-arousal class; sad and neutral count as low
  valence  = (p(happy) - p(angry) - p(sad)) / (p(happy) + p(angry) + p(sad))
             in [-1, 1]; neutral is excluded, so this is the balance of positive vs negative among the emotional mass
  valence_mass = p(happy) - p(angry) - p(sad)         the same balance without renormalising (shrinks towards 0 when
             the clip is judged neutral); reported next to ``valence`` because the renormalised value is noisy when
             almost all mass is on neutral

For a group of clips use ``group_valence``: the ratio of the summed numerator and denominator (a mass-weighted mean),
which is stable when individual clips have almost no emotional mass.
"""

from __future__ import annotations

import numpy as np

CLASSES = ("neutral", "happy", "angry", "sad")
HIGH_AROUSAL = ("angry", "happy")
POSITIVE, NEGATIVE = ("happy",), ("angry", "sad")


def judge_arousal(p: dict) -> np.ndarray:
    return sum(np.asarray(p[c], dtype=float) for c in HIGH_AROUSAL)


def valence_parts(p: dict) -> tuple[np.ndarray, np.ndarray]:
    """(numerator, denominator) of the neutral-excluded valence."""
    pos = sum(np.asarray(p[c], dtype=float) for c in POSITIVE)
    neg = sum(np.asarray(p[c], dtype=float) for c in NEGATIVE)
    return pos - neg, pos + neg


def judge_valence(p: dict, eps: float = 1e-9) -> np.ndarray:
    num, den = valence_parts(p)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > eps, num / den, np.nan)


def group_valence(p: dict) -> float:
    num, den = valence_parts(p)
    ok = np.isfinite(num) & np.isfinite(den)
    return float(num[ok].sum() / den[ok].sum()) if den[ok].sum() > 0 else float("nan")


def probs_from(df, prefix: str) -> dict:
    """{class: column values} for a recognizer prefix such as ``crowd_mean`` or ``cremad_crowd_judge_wav2vec2_base``."""
    return {c: df[f"{prefix}__p_{c}"].to_numpy(dtype=float) for c in CLASSES}
