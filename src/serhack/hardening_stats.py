"""Small, model-free computations for the Part B hardening analysis (scripts/hardening_analysis.py).

All functions take plain arrays / ``Dist`` objects from serhack.stats, so they are unit-testable on synthetic data.

* ``tv_shift``: per-clip total-variation shift 0.5 * sum_c |p_c(processed) - p_c(unprocessed)| of a 4-class distribution
  (a sign-free size of the change caused by artefact-only processing).
* ``linear_slope``: OLS slope of a set of paired ``Dist`` values against fixed x positions (e.g. gain in dB); the slope
  is a fixed linear combination of the inputs, so its draws stay paired with everything else from the same bootstrap.
* ``abs_dist`` / ``magnitude_diff``: |Dist| and |hardened| - |baseline| with paired draws.
* ``actor_ratio``: each clip carries its actor's mean gain / mean neutral->acted gap (the actor-level gap-normalised
  score of reanalysis_v2.gap_and_transfer, as a per-clip vector for ClusterBootstrap.mean(actor_level=True)).
* ``completeness``: whether a run group / store is complete enough to analyse, with a reason.
"""

from __future__ import annotations

import numpy as np

from serhack.stats import Dist

CLASSES4 = ("neutral", "happy", "angry", "sad")


def tv_shift(new: dict, old: dict, classes=CLASSES4) -> np.ndarray:
    """0.5 * sum_c |new[c] - old[c]| per clip (NaN where any class is NaN). Arrays may be (C,) or (S, C)."""
    d = [np.abs(np.asarray(new[c], dtype=float) - np.asarray(old[c], dtype=float)) for c in classes]
    return 0.5 * np.sum(d, axis=0)


def linear_slope(xs, dists: list[Dist], include_origin: bool = False) -> Dist:
    """OLS slope of y against x where y_k = dists[k] (paired draws). ``include_origin`` adds the fixed point (0, 0)
    (e.g. the unedited clip at 0 dB, whose change is exactly 0)."""
    xs = [float(x) for x in xs]
    pts = [d.point for d in dists]
    draws = [d.draws for d in dists]
    if include_origin:
        xs, pts = xs + [0.0], pts + [0.0]
        draws = draws + [np.zeros_like(draws[0])]
    x = np.asarray(xs)
    w = (x - x.mean()) / np.sum((x - x.mean()) ** 2)
    return Dist(float(np.dot(w, pts)), np.tensordot(w, np.stack(draws), axes=1))


def abs_dist(d: Dist) -> Dist:
    return Dist(abs(d.point), np.abs(d.draws))


def magnitude_diff(hardened: Dist, baseline: Dist) -> Dist:
    """|hardened| - |baseline| on paired draws (negative = hardened moves less)."""
    return abs_dist(hardened) - abs_dist(baseline)


def actor_ratio(edit: np.ndarray, neutral: np.ndarray, acted: np.ndarray, actors: np.ndarray) -> np.ndarray:
    """(C,) -> each clip carries its actor's mean(edit - neutral) / mean(acted - neutral) over clips with an acted
    reference; NaN for actors without references or with a zero gap."""
    edit, neutral, acted, actors = (np.asarray(v) for v in (edit, neutral, acted, actors))
    ok = np.isfinite(acted) & np.isfinite(edit) & np.isfinite(neutral)
    out = np.full(len(edit), np.nan)
    for a in np.unique(actors):
        m = ok & (actors == a)
        if m.any():
            g = float(np.mean(acted[m] - neutral[m]))
            if g != 0:
                out[actors == a] = float(np.mean(edit[m] - neutral[m])) / g
    return out


def completeness(n_seeds_found: int, n_seeds_expected: int, finite_share: float, min_share: float = 0.99) -> tuple[bool, str]:
    """A run group is analysable when all expected seeds exist and (almost) every clip has a finite score."""
    if n_seeds_found < n_seeds_expected:
        return False, f"{n_seeds_found}/{n_seeds_expected} seeds evaluated"
    if not np.isfinite(finite_share) or finite_share < min_share:
        return False, f"only {finite_share:.1%} of final-checkpoint clips scored"
    return True, "complete"
