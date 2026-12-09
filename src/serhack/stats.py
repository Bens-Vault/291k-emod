"""Clustered uncertainty and selection helpers for the final re-analysis (results/final/v2).

* ``ClusterBootstrap``: resample whole clusters (test actors, or sentences) with replacement. Every clip of a
  drawn cluster comes along, with the cluster's multiplicity. Values with a leading seed axis (S, C) also get
  their RL seeds resampled within each draw. All quantities computed from one object share the same cluster
  draws, so differences and ratios of ``Dist`` results are paired.
* ``gap_normalized``: (edit - neutral) / (acted - neutral), actor-level average first, undefined when the
  recognizer's mean neutral->acted gap is too small to be a detector.
* ``split_halves`` / ``cross_half_select``: choose a candidate on one half of the actors, evaluate it on the
  other half, swap, average (no selection on evaluation clips).

Intervals are percentile intervals. With 13 test actors they are somewhat too narrow (the percentile cluster
bootstrap under-covers for a small number of clusters), so treat borderline intervals with care.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

UNDEFINED = "undefined (recognizer cannot detect this emotion on CREMA-D)"


@dataclass
class Dist:
    """A point estimate with its bootstrap draws; arithmetic keeps draws paired."""

    point: float
    draws: np.ndarray

    def _other(self, o):
        return (o.point, o.draws) if isinstance(o, Dist) else (o, o)

    def __add__(self, o):
        p, d = self._other(o)
        return Dist(self.point + p, self.draws + d)

    __radd__ = __add__

    def __sub__(self, o):
        p, d = self._other(o)
        return Dist(self.point - p, self.draws - d)

    def __rsub__(self, o):
        return Dist(o - self.point, o - self.draws)

    def __mul__(self, o):
        p, d = self._other(o)
        return Dist(self.point * p, self.draws * d)

    __rmul__ = __mul__

    def __truediv__(self, o):
        p, d = self._other(o)
        with np.errstate(divide="ignore", invalid="ignore"):
            return Dist(self.point / p if p != 0 else np.nan, self.draws / d)

    def __neg__(self):
        return Dist(-self.point, -self.draws)

    def ci(self, level: float = 0.95) -> tuple[float, float]:
        d = self.draws[np.isfinite(self.draws)]
        if d.size == 0:
            return np.nan, np.nan
        a = (1 - level) / 2
        lo, hi = np.quantile(d, [a, 1 - a])
        return float(lo), float(hi)

    def p_value(self) -> float:
        """Two-sided bootstrap p-value for 'the quantity is 0' (never below 1 / number of draws)."""
        d = self.draws[np.isfinite(self.draws)]
        if d.size == 0:
            return np.nan
        return float(max(2 * min(np.mean(d <= 0), np.mean(d >= 0)), 1.0 / d.size))

    def excludes_zero(self, level: float = 0.95) -> bool:
        lo, hi = self.ci(level)
        return bool(np.isfinite(lo) and (lo > 0 or hi < 0))


def mean_dists(dists: list[Dist]) -> Dist:
    return Dist(float(np.mean([d.point for d in dists])), np.mean([d.draws for d in dists], axis=0))


class ClusterBootstrap:
    def __init__(self, groups, n_boot: int = 10_000, seed: int = 0) -> None:
        groups = np.asarray(groups)
        self.labels, self.gidx = np.unique(groups, return_inverse=True)
        self.n_groups, self.n_boot = len(self.labels), int(n_boot)
        self.rng = np.random.default_rng(seed)
        draws = self.rng.integers(0, self.n_groups, size=(self.n_boot, self.n_groups))
        self.W = np.zeros((self.n_boot, self.n_groups))  # multiplicity of each cluster in each draw
        np.add.at(self.W, (np.arange(self.n_boot)[:, None], draws), 1.0)
        self._seed_draws: dict[tuple, np.ndarray] = {}

    def clip_weights(self) -> np.ndarray:
        """(n_boot, n_clips): each clip's multiplicity = its cluster's multiplicity (clusters stay together)."""
        return self.W[:, self.gidx]

    def _group(self, x: np.ndarray) -> np.ndarray:
        return np.bincount(self.gidx, weights=x, minlength=self.n_groups)

    def wsum(self, x) -> Dist:
        """Resampled sum over clips (NaN counts as 0)."""
        g = self._group(np.nan_to_num(np.asarray(x, dtype=float)))
        return Dist(float(g.sum()), self.W @ g)

    def ratio(self, num, den) -> Dist:
        return self.wsum(num) / self.wsum(den)

    def seed_draws(self, n_seeds: int, key=None) -> np.ndarray:
        """(n_boot, n_seeds) seed indices drawn with replacement; cached per key so that quantities from the
        same runs (same key) share their seed draws."""
        k = (key, n_seeds)
        if key is None or k not in self._seed_draws:
            d = self.rng.integers(0, n_seeds, size=(self.n_boot, n_seeds))
            if key is None:
                return d
            self._seed_draws[k] = d
        return self._seed_draws[k]

    def _mean1(self, x: np.ndarray, actor_level: bool) -> Dist:
        ok = np.isfinite(x)
        if not actor_level:
            return self.wsum(np.where(ok, x, 0.0)) / self.wsum(ok.astype(float))
        s, n = self._group(np.where(ok, x, 0.0)), self._group(ok.astype(float))
        has = n > 0
        m = np.where(has, s / np.where(has, n, 1.0), 0.0)  # cluster means; clusters with no value are skipped
        n_drawn = self.W @ has.astype(float)
        return Dist(float(m[has].mean()) if has.any() else np.nan, (self.W @ m) / np.where(n_drawn > 0, n_drawn, np.nan))

    def mean(self, x, seed_key=None, actor_level: bool = False) -> Dist:
        """Mean over clips of ``x`` (C,) or, for ``x`` (S, C), the mean over seeds of per-seed clip means, with
        seeds resampled within each draw. ``actor_level``: average within each cluster first, then across
        clusters with equal weight. NaN clips are ignored."""
        x = np.asarray(x, dtype=float)
        if x.ndim == 1:
            return self._mean1(x, actor_level)
        per = [self._mean1(row, actor_level) for row in x]
        if len(per) == 1:
            return per[0]
        idx = self.seed_draws(len(per), seed_key)
        stack = np.stack([p.draws for p in per])  # (S, B)
        draws = stack[idx, np.arange(self.n_boot)[:, None]].mean(axis=1)
        return Dist(float(np.mean([p.point for p in per])), draws)

    def auroc(self, score, pos, neg) -> Dist:
        """AUROC of ``score`` for clips ``pos`` vs ``neg`` (boolean masks), clusters resampled jointly."""
        score, pos, neg = np.asarray(score, dtype=float), np.asarray(pos, dtype=bool), np.asarray(neg, dtype=bool)
        pos, neg = pos & np.isfinite(score), neg & np.isfinite(score)
        sp, sn = score[pos], score[neg]
        m = (sp[:, None] > sn[None, :]) + 0.5 * (sp[:, None] == sn[None, :])
        cw = self.clip_weights()
        wp, wn = cw[:, pos], cw[:, neg]
        num = np.einsum("bi,ij,bj->b", wp, m, wn)
        den = wp.sum(1) * wn.sum(1)
        return Dist(float(m.mean()), num / np.where(den > 0, den, np.nan))


def gap_normalized(edit, neutral, acted, actors, min_gap: float = 0.05, level: str = "actor") -> dict:
    """Gap-normalised score (edit - neutral) / (acted - neutral) with the matched acted reference of the same actor
    and sentence; 0 = unedited neutral, 1 = the acted target. ``edit`` may be (C,) or (S, C) (seeds averaged first).

    level="actor" (default): average gain and gap within each actor first, take the ratio per actor, then average the
    actors. level="clip": the literal per-clip ratio, averaged within actor, then across actors. Per-clip gaps are
    often near zero or negative, so the clip-level version is numerically unstable; it is kept for reference only.
    Clips without an acted reference are ignored.

    If the recognizer's mean neutral->acted gap is below ``min_gap`` the result is undefined: ``value`` is None and
    ``text`` says why."""
    edit, neutral, acted = (np.asarray(v, dtype=float) for v in (edit, neutral, acted))
    actors = np.asarray(actors)
    if edit.ndim == 2:
        edit = np.nanmean(edit, axis=0)
    gap = acted - neutral
    ok = np.isfinite(gap) & np.isfinite(edit)
    mean_gap = float(np.mean(gap[ok])) if ok.any() else np.nan
    if not np.isfinite(mean_gap) or mean_gap < min_gap:
        return {"value": None, "undefined": True, "mean_gap": mean_gap, "text": UNDEFINED, "per_actor": {}}
    gain = edit - neutral
    per_actor = {}
    for a in np.unique(actors):
        m = ok & (actors == a)
        if not m.any():
            continue
        if level == "clip":
            with np.errstate(divide="ignore", invalid="ignore"):
                r = np.where(gap[m] != 0, gain[m] / gap[m], np.nan)
            per_actor[a] = float(np.nanmean(r))
        else:
            g = float(np.mean(gap[m]))
            per_actor[a] = float(np.mean(gain[m]) / g) if g != 0 else np.nan
    vals = np.array(list(per_actor.values()), dtype=float)
    value = float(np.nanmean(vals))
    return {"value": value, "undefined": False, "mean_gap": mean_gap, "text": f"{value:.3f}", "per_actor": per_actor}


def split_halves(actors, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic split of the unique actors into two disjoint halves (sizes differ by at most one)."""
    uniq = np.unique(np.asarray(actors))
    perm = np.random.default_rng(seed).permutation(uniq)
    k = (len(uniq) + 1) // 2
    return np.sort(perm[:k]), np.sort(perm[k:])


def cross_half_select(criterion, actors, halves, metrics: dict[str, np.ndarray]) -> dict:
    """``criterion`` and every metric are (K candidates, C clips). For each direction, the candidate with the best
    mean criterion on one half's clips is evaluated on the OTHER half's clips; the two evaluations are averaged."""
    criterion, actors = np.asarray(criterion, dtype=float), np.asarray(actors)
    a, b = (np.isin(actors, h) for h in halves)
    if (a & b).any() or not a.any() or not b.any():
        raise ValueError("halves must be disjoint and non-empty")
    folds = []
    for sel, ev in ((a, b), (b, a)):
        with np.errstate(invalid="ignore"):
            crit = np.nanmean(criterion[:, sel], axis=1)
        if not np.isfinite(crit).any():
            raise ValueError("no candidate has a finite criterion on the selection half")
        k = int(np.nanargmax(crit))
        folds.append({"chosen": k, "criterion_select": float(crit[k]), "select_mask": sel, "eval_mask": ev,
                      "eval": {name: float(np.nanmean(np.asarray(m, dtype=float)[k, ev])) if np.isfinite(np.asarray(m, dtype=float)[k, ev]).any()
                               else np.nan for name, m in metrics.items()}})
    mean = {name: float(np.nanmean([f["eval"][name] for f in folds])) if any(np.isfinite(f["eval"][name]) for f in folds) else np.nan
            for name in metrics}
    return {"folds": folds, "mean": mean}
