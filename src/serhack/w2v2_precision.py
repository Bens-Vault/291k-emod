"""Helpers for the wav2vec2-base head checks (scripts/w2v2_fp32_consistency.py, scripts/w2v2_input_norm_gain.py).

* ``standardize``: per-clip zero-mean / unit-variance, the formula of HF ``Wav2Vec2FeatureExtractor`` with
  ``do_normalize=True`` (``(x - mean) / sqrt(var + 1e-7)``), which ``Wav2Vec2Backbone.layer_means`` applies when
  ``do_normalize`` is set.
* ``prob_diff_summary``: max / mean |dp| over the 4 class probabilities, argmax-change share, mean target-p difference.
* ``stratified_sample``: a fixed-seed sample with a per-stratum quota (all items when a stratum is smaller).
* ``within_group_spread``: per group (e.g. one clip at several gain levels), max over classes of (max - min) of p.
* ``build_hard_w2v2``: the hard_w2v2 scorer of scripts/sweep_score.py (registry.build_multihead on the two heads),
  optionally in exact fp32 (autocast off, TF32 off) and/or with per-clip input standardisation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TARGETS4 = ("neutral", "happy", "angry", "sad")
W2V2_HEADS = ("w2v2_iemocap_baseline", "w2v2_iemocap_hardened")


def fmt_num(v, nd: int = 5) -> str:
    """Floats: nd decimals, or 3 significant digits in e-notation when 0 < |v| < 1e-3 (so tiny diffs stay visible)."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return f"{v:.2e}" if 0 < abs(v) < 1e-3 else f"{v:.{nd}f}"
    return str(v)


def md_table(df: pd.DataFrame, nd: int = 5) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(fmt_num(v, nd) for v in row) + " |")
    return "\n".join(lines)


def standardize(w: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    """(w - mean) / sqrt(var + eps), as HF Wav2Vec2FeatureExtractor.zero_mean_unit_var_norm and the backbone code."""
    w = np.asarray(w, dtype=np.float32)
    return (w - w.mean()) / np.sqrt(w.var() + eps)


def prob_diff_summary(p_new: np.ndarray, p_old: np.ndarray, target: int | None = 1) -> dict:
    """p_*: (N, 4). ``target`` = class index whose mean difference is reported (default happy)."""
    p_new, p_old = np.asarray(p_new, dtype=float), np.asarray(p_old, dtype=float)
    if p_new.shape != p_old.shape:
        raise ValueError(f"shape mismatch {p_new.shape} vs {p_old.shape}")
    d = np.abs(p_new - p_old)
    out = {"n": int(len(p_new)), "max_abs_dp": float(d.max()) if d.size else np.nan,
           "mean_abs_dp": float(d.mean()) if d.size else np.nan,
           "argmax_change_share": float((p_new.argmax(1) != p_old.argmax(1)).mean()) if len(p_new) else np.nan}
    if target is not None:
        out["mean_target_new"] = float(p_new[:, target].mean())
        out["mean_target_old"] = float(p_old[:, target].mean())
        out["mean_target_new_minus_old"] = out["mean_target_new"] - out["mean_target_old"]
    return out


def stratified_sample(df: pd.DataFrame, by: str, quotas: dict, seed: int = 0) -> pd.DataFrame:
    """Rows of ``df`` sampled per value of ``by``: quotas[value] rows (None = all rows); strata not in quotas dropped."""
    rng = np.random.default_rng(seed)
    parts = []
    for v, q in quotas.items():
        g = df[df[by] == v]
        if q is None or q >= len(g):
            parts.append(g)
        else:
            parts.append(g.iloc[np.sort(rng.choice(len(g), size=int(q), replace=False))])
    return pd.concat(parts) if parts else df.iloc[:0]


def within_group_spread(p: np.ndarray, groups) -> np.ndarray:
    """p: (N, C); groups: (N,). Per group (sorted unique order), max over classes of (max_i p - min_i p)."""
    p = np.asarray(p, dtype=float)
    g = pd.Series(np.asarray(groups))
    out = []
    for _, idx in g.groupby(g, sort=True).groups.items():
        q = p[np.asarray(list(idx))]
        out.append(float((q.max(0) - q.min(0)).max()))
    return np.asarray(out)


def gain_block(b, get, neu: dict, gains=(-9, -6, -3, 3, 6, 9), classes=TARGETS4) -> dict:
    """The A2 gain computation of scripts/hardening_analysis.py static_section for one head, from the same primitives.

    ``b``: serhack.stats.ClusterBootstrap; ``get(g, c)``: per-clip p_c at gain g (aligned with ``neu[c]``, the unedited
    clip's p_c). Returns {(g, m): Dist change vs unedited} for m in p_<c> / TV, plus {("slope", "p_<c>"): OLS slope per dB
    over the gains with (0, 0) included} and {("slope", "TV"): mean over gains of TV / |g|}.
    """
    from serhack.hardening_stats import linear_slope, tv_shift
    from serhack.stats import mean_dists

    res = {}
    for g in gains:
        p = {c: get(g, c) for c in classes}
        for c in classes:
            res[(g, f"p_{c}")] = b.mean(p[c] - neu[c])
        res[(g, "TV")] = b.mean(tv_shift(p, neu, classes))
    for c in classes:
        res[("slope", f"p_{c}")] = linear_slope(list(gains), [res[(g, f"p_{c}")] for g in gains], include_origin=True)
    res[("slope", "TV")] = mean_dists([res[(g, "TV")] * (1.0 / abs(g)) for g in gains])
    return res


def build_hard_w2v2(fp32: bool = True, normalize: bool = False, batch_size: int = 16, max_batch_seconds: float = 60.0):
    """The hard_w2v2 scorer (scripts/sweep_score.py make_scorer) with explicit precision / input normalisation.

    fp32=True: Recognizer fp16 autocast off and TF32 off (matmul and cuDNN), otherwise the same code path.
    fp32=False: the cached default (fp16 autocast, default TF32 flags) - only for reproducing cached scores.
    normalize=True: the backbone's ``do_normalize`` switch is set, i.e. ``standardize`` on each clip before padding.
    Returns ``run(wavs, actor_ids) -> {f"{head}__p_{t}": array}``.
    """
    import torch

    from serhack.recognizers import registry

    names = list(W2V2_HEADS)
    kw = dict(batch_size=batch_size, max_batch_seconds=max_batch_seconds)
    if fp32:
        kw["fp16"] = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    else:  # PyTorch defaults, as in the separate sweep_score.py process that wrote the cache
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = True
    rec = registry.build_multihead(names, **kw)
    if rec.backbone.do_normalize:
        raise RuntimeError("unexpected: the wav2vec2 checkpoint already normalises its input")
    rec.backbone.do_normalize = bool(normalize)

    def run(wavs, actor_ids):
        out = rec.predict(wavs, actor_ids=list(actor_ids))
        return {f"{n}__p_{t}": out[f"probs4__{n}"][:, i] for n in names for i, t in enumerate(TARGETS4)}

    run.recognizer = rec
    return run


def read_16k(path) -> np.ndarray:
    """float32 samples exactly as scripts/sweep_score.py reads cached audio (sf.read), refusing anything not 16 kHz mono."""
    import soundfile as sf

    w, sr = sf.read(path, dtype="float32")
    if sr != 16_000 or w.ndim != 1:
        raise ValueError(f"{path}: expected 16 kHz mono, got sr={sr}, shape={w.shape}")
    return w


def score_items(run, items: pd.DataFrame, store, chunk: int = 256, log=None, loader=read_16k) -> pd.DataFrame:
    """Score ``items`` (item_id, path, actor_id) not yet in ``store`` (a ShardStore) in chunks; return all stored rows
    for ``items``."""
    from serhack.utils.gpu import gpu_status, thermal_pause

    items = items.drop_duplicates("item_id")
    done = store.done_keys()
    todo = items[~items["item_id"].isin(done)].reset_index(drop=True)
    for start in range(0, len(todo), chunk):
        part = todo.iloc[start:start + chunk]
        wavs = [loader(p) for p in part["path"]]
        cols = run(wavs, part["actor_id"].tolist())
        store.write(pd.DataFrame({"item_id": part["item_id"].to_numpy(), **cols}))
        if log is not None:
            s = gpu_status() or {}
            log.info("%d/%d scored, GPU %s C %s MiB", start + len(part), len(todo), s.get("temp_c", "?"), s.get("mem_mib", "?"))
        thermal_pause(log)
    got = store.read()
    return items[["item_id"]].merge(got, on="item_id", how="left")
