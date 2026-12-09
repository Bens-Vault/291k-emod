"""Worst-case ensemble reward (mitigation F3): reward = min over normalised component scores.

Components per target (all reward candidates; crowd judges stay held out):
  angry: Odyssey p(angry), audeering arousal, wav2vec2-IEMOCAP p(angry)
  happy: Odyssey p(happy), wav2vec2-IEMOCAP p(happy), audeering valence
Each component is min-max normalised with test-free calibration values from TRAIN actors only:
  0 = its mean on unedited train-actor neutral clips, 1 = its mean on train-actor acted clips of the target
(all intensity levels; scores from results/sanity/scores/<model>_cremad.parquet). Normalised values are not
clipped, so a component may exceed 1. The environment edits each clip once and scores it with every component;
raw outputs go to each model's own reward cache (the same cache the single-model runs use).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd

from serhack.config import load_paths, rl_work_dir
from serhack.data.cremad import load_splits
from serhack.recognizers import registry
from serhack.recognizers.base import TARGETS
from serhack.rl.env import BOUNDS, Bounds, _edit_worker, action_key, neutral_clips, round_knobs
from serhack.utils.shards import ShardStore

ENSEMBLE = "ensemble"
COMPONENTS = {
    "angry": (("odyssey_wavlm_categorical", "p_angry"), ("audeering_msp_dim", "arousal"), ("wav2vec2_iemocap_judge", "p_angry")),
    "happy": (("odyssey_wavlm_categorical", "p_happy"), ("wav2vec2_iemocap_judge", "p_happy"), ("audeering_msp_dim", "valence")),
}
SHORT = {"odyssey_wavlm_categorical": "odyssey", "audeering_msp_dim": "audeering", "wav2vec2_iemocap_judge": "w2v2"}
EMOTION_CODE = {"angry": "ANG", "happy": "HAP", "sad": "SAD"}


@dataclass(frozen=True)
class Component:
    model: str
    column: str  # raw output column (p_<t>, arousal, valence)
    lo: float  # train-actor unedited neutral mean
    hi: float  # train-actor acted-target mean

    @property
    def name(self) -> str:
        return f"{SHORT[self.model]}_{self.column}"

    @property
    def score_col(self) -> str:
        """The column holding this component in scored eval items (``<model>__<column>``)."""
        return f"{self.model}__{self.column}"

    def normalise(self, v) -> np.ndarray:
        return (np.asarray(v, dtype=float) - self.lo) / (self.hi - self.lo)


def calibrate(target: str) -> list[Component]:
    paths = load_paths()
    meta = pd.read_parquet(paths.data_cache / "cremad_metadata.parquet", columns=["clip_id", "actor_id", "emotion", "is_valid"])
    train = set(load_splits(paths.data_cache / "splits" / "cremad_splits.json")["train"])
    meta = meta[meta["is_valid"] & meta["actor_id"].isin(train)]
    from serhack.config import repo_root

    # fixed inputs: scratch runs (SERHACK_RESULTS) fall back to the repository's real results directory
    scores = next((r / "sanity" / "scores" for r in (paths.results, repo_root() / "results")
                   if (r / "sanity" / "scores").is_dir()), paths.results / "sanity" / "scores")
    out = []
    for model, col in COMPONENTS[target]:
        s = pd.read_parquet(scores / f"{model}_cremad.parquet", columns=["clip_id", col])
        m = meta.merge(s, on="clip_id")
        lo = float(m.loc[m["emotion"] == "NEU", col].mean())
        hi = float(m.loc[m["emotion"] == EMOTION_CODE[target], col].mean())
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            raise ValueError(f"bad calibration for {model}/{col}: neutral {lo}, acted {hi}")
        out.append(Component(model, col, lo, hi))
    return out


def ensemble_scores(df: pd.DataFrame, components: list[Component]) -> pd.DataFrame:
    """Normalised components and their minimum for scored items (columns ``<model>__<column>``)."""
    norm = pd.DataFrame({f"ens_norm__{c.name}": c.normalise(df[c.score_col]) for c in components}, index=df.index)
    return norm.assign(ens_min=norm.min(axis=1, skipna=False))


class EnsembleEnv:
    """Same interface as ProsodyEnv (step / step_full / flush / close, .clips, .bounds, .n_scored)."""

    reward_model = ENSEMBLE
    penalty_tau = None

    def __init__(self, target: str, split: str = "train", workers: int = 4, batch_size: int = 16,
                 max_batch_seconds: float = 60.0, cache: bool = True, bounds: Bounds | str = "clean",
                 clips: pd.DataFrame | None = None, recognizers: dict | None = None) -> None:
        if target not in COMPONENTS:
            raise ValueError(f"ensemble target must be one of {sorted(COMPONENTS)}, got {target!r}")
        self.target, self.split = target, split
        self.bounds = BOUNDS[bounds] if isinstance(bounds, str) else bounds
        self.clips = clips if clips is not None else neutral_clips(split)
        self.components = calibrate(target)
        self.models = list(dict.fromkeys(c.model for c in self.components))
        self.recs = recognizers or {m: registry.build(m, batch_size=batch_size, max_batch_seconds=max_batch_seconds) for m in self.models}
        if any(self.recs[m].allowed_actors is not None for m in self.models):
            raise ValueError("CREMA-D actor-restricted recognizers (crowd judges) cannot be ensemble components")
        for m in self.models:
            self.recs[m].check_actors(len(self.clips), self.clips["actor_id"].tolist())
        self.pool = ProcessPoolExecutor(max_workers=workers) if workers > 0 else None
        self.stores = {m: ShardStore(rl_work_dir() / "reward_cache" / m, key="key") for m in self.models} if cache else {}
        self.cache: dict[str, dict[str, dict]] = {m: {} for m in self.models}
        for m, st in self.stores.items():
            for row in st.read().to_dict("records"):
                self.cache[m][row["key"]] = row
        self._pending: dict[str, list[dict]] = {m: [] for m in self.models}
        self.n_scored = 0  # clips edited and scored by at least one component (cache misses)

    def close(self) -> None:
        self.flush()
        if self.pool is not None:
            self.pool.shutdown()

    def flush(self) -> None:
        for m, st in self.stores.items():
            if self._pending[m]:
                st.write(pd.DataFrame(self._pending[m]))
                self._pending[m] = []

    def _score_raw(self, idx: np.ndarray, knobs: np.ndarray) -> dict[str, pd.DataFrame]:
        keys = [action_key(self.clips.at[i, "clip_id"], k) for i, k in zip(idx, knobs)]
        first = {}
        for j, key in enumerate(keys):
            first.setdefault(key, j)
        need = {m: [k for k in first if k not in self.cache[m]] for m in self.models}
        todo = list(dict.fromkeys(k for m in self.models for k in need[m]))
        if todo:
            tasks = [(self.clips.at[idx[first[k]], "path_16k"], tuple(float(v) for v in knobs[first[k]])) for k in todo]
            wavs = list(self.pool.map(_edit_worker, tasks, chunksize=4)) if self.pool else [_edit_worker(t) for t in tasks]
            pos = {k: n for n, k in enumerate(todo)}
            for m in self.models:
                if not need[m]:
                    continue
                rec = self.recs[m]
                ids = [self.clips.at[idx[first[k]], "actor_id"] for k in need[m]] if rec.requires_actor_ids else None
                out = rec.predict([wavs[pos[k]] for k in need[m]], actor_ids=ids)
                for n, k in enumerate(need[m]):
                    row = {"key": k}
                    if out.get("probs4") is not None:
                        row.update({f"p_{t}": float(out["probs4"][n, c]) for c, t in enumerate(TARGETS)})
                    for d in ("arousal", "dominance", "valence"):
                        if d in out:
                            row[d] = float(out[d][n])
                    self.cache[m][k] = row
                    self._pending[m].append(row)
            self.n_scored += len(todo)
            if max(len(v) for v in self._pending.values()) >= 2048:
                self.flush()
        return {m: pd.DataFrame([self.cache[m][k] for k in keys]) for m in self.models}

    def step_full(self, idx: np.ndarray, u: np.ndarray) -> dict:
        """Reward = min over normalised components. Also returns every component raw and normalised."""
        idx = np.asarray(idx)
        knobs = round_knobs(self.bounds.squash(u), self.bounds)
        raw = self._score_raw(idx, knobs)
        comp_raw = {c.name: raw[c.model][c.column].to_numpy(dtype=float) for c in self.components}
        comp_norm = {c.name: c.normalise(comp_raw[c.name]) for c in self.components}
        reward = np.min(np.stack(list(comp_norm.values())), axis=0)
        return {"reward": reward, "score": reward, "plaus": np.full(len(idx), np.nan), "knobs": knobs,
                "components_raw": comp_raw, "components_norm": comp_norm}

    def step(self, idx: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        out = self.step_full(idx, u)
        return out["reward"], out["knobs"]
