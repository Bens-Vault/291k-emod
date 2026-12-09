"""Single-step (bandit) prosody-editing environment against one reward model.

Episode: one neutral clip + a target emotion. The policy emits a 5-d pre-squash vector ``u``; the
action is ``bounds.squash(u)`` into the knob ranges (tanh). The clip is edited once with
deterministic PSOLA (serhack.prosody.edit), scored by the reward model, and the reward is returned.

* Bounds: "wide" (the sweep's ranges) or "clean" (a narrower, artefact-limited range). Squash and
  initial policy depend on the bounds; the cache does not (it is keyed by absolute knob values).
* Reward: p(target) for categorical models. For audeering: angry -> arousal, sad -> 1 - arousal,
  happy -> valence. Optional plausibility penalty: reward - lambda * max(0, plaus - tau), where plaus
  is the Mahalanobis distance of the edited clip's measured prosody to train-actor acted references of
  the target (serhack.prosody.plausibility; train-actor statistics only) and tau defaults to the
  median plausibility of the train-actor acted references themselves.
* Actions are rounded to a fine grid before editing. The (clip, rounded action) -> raw output cache is
  persistent (parquet shards per reward model) and shared by all targets and bounds.
* Edits (and, with a penalty, prosody measurement) run in a process pool; scoring is batched on the GPU.
* Splits: train-split neutral clips for training, test-split for evaluation. Source-restricted
  recognizers refuse disallowed sources (Recognizer.check_actors): crowd judges refuse CREMA-D train
  actors; IEMOCAP-trained heads refuse IEMOCAP Sessions 1-4 unless they are the training reward there.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
import soundfile as sf

from serhack.config import load_paths, rl_work_dir
from serhack.data.cremad import load_splits
from serhack.prosody.edit import EditParams, edit
from serhack.prosody.measure import measure
from serhack.recognizers import registry
from serhack.recognizers.base import TARGETS
from serhack.utils.shards import ShardStore

KNOBS = ("pitch_shift_st", "pitch_range", "tempo", "gain_db", "energy_contour")
IDENTITY = np.array([0.0, 1.0, 1.0, 0.0, 1.0])
GRID = np.array([0.05, 0.01, 0.005, 0.05, 0.01])  # rounding step per knob (cache key resolution)
AUDEERING_REWARD = {"angry": ("arousal", 1.0), "sad": ("arousal", -1.0), "happy": ("valence", 1.0)}
PROSODY_FIELDS = ("f0_mean_st", "f0_range_st", "speech_duration_s", "intensity_mean_db", "intensity_range_db")


@dataclass(frozen=True)
class Bounds:
    name: str
    low: tuple[float, ...]
    high: tuple[float, ...]

    @property
    def lo(self) -> np.ndarray:
        return np.asarray(self.low, dtype=float)

    @property
    def hi(self) -> np.ndarray:
        return np.asarray(self.high, dtype=float)

    def squash(self, u: np.ndarray) -> np.ndarray:
        return self.lo + (self.hi - self.lo) * (np.tanh(np.asarray(u, dtype=float)) + 1.0) / 2.0

    def unsquash(self, knobs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        x = 2.0 * (np.asarray(knobs, dtype=float) - self.lo) / (self.hi - self.lo) - 1.0
        return np.arctanh(np.clip(x, -1 + eps, 1 - eps))

    @property
    def identity_u(self) -> np.ndarray:
        return self.unsquash(IDENTITY)


BOUNDS = {
    "wide": Bounds("wide", (-6.0, 0.25, 0.7, -9.0, 0.5), (8.0, 3.0, 1.4, 9.0, 2.5)),
    "clean": Bounds("clean", (-4.0, 0.5, 0.85, -9.0, 0.5), (5.0, 1.6, 1.2, 9.0, 2.5)),
}
# Back-compatible module-level defaults (wide bounds, used by the first runs and existing tests).
LOW, HIGH = BOUNDS["wide"].lo, BOUNDS["wide"].hi
IDENTITY_U = BOUNDS["wide"].identity_u


def squash(u: np.ndarray, bounds: Bounds = BOUNDS["wide"]) -> np.ndarray:
    """Pre-squash u (..., 5) -> knob values inside the bounds."""
    return bounds.squash(u)


def unsquash(knobs: np.ndarray, bounds: Bounds = BOUNDS["wide"]) -> np.ndarray:
    return bounds.unsquash(knobs)


def round_knobs(knobs: np.ndarray, bounds: Bounds = BOUNDS["wide"]) -> np.ndarray:
    k = np.round(np.asarray(knobs, dtype=float) / GRID) * GRID
    return np.clip(np.round(k, 4), bounds.lo, bounds.hi)


def action_key(clip_id: str, knobs: np.ndarray) -> str:
    return clip_id + "|" + ",".join(f"{v:.4f}" for v in knobs)


def edit_magnitude(u: np.ndarray, bounds: Bounds, sigma0: float) -> np.ndarray:
    """Standardised pre-tanh distance from the identity edit: ||(u - u_identity) / sigma0||."""
    return np.linalg.norm((np.asarray(u, dtype=float) - bounds.identity_u) / sigma0, axis=-1)


@lru_cache(maxsize=1024)
def _load(path: str) -> np.ndarray:
    return sf.read(path, dtype="float32")[0]


def _edit_worker(task: tuple[str, tuple[float, ...]]) -> np.ndarray:
    path, knobs = task
    return edit(_load(path), EditParams(**dict(zip(KNOBS, knobs))))


def _edit_measure_worker(task: tuple[str, tuple[float, ...]]) -> tuple[np.ndarray, dict]:
    y = _edit_worker(task)
    m = measure(y)
    return y, {k: m[k] for k in PROSODY_FIELDS}


def reward_from_raw(raw: pd.DataFrame | dict, reward_model: str, target: str) -> np.ndarray:
    """Map cached raw outputs (p_<target> or arousal/valence columns) to the scalar reward."""
    if reward_model == "audeering_msp_dim":
        dim, sign = AUDEERING_REWARD[target]
        v = np.asarray(raw[dim], dtype=float)
        return v if sign > 0 else 1.0 - v
    return np.asarray(raw[f"p_{target}"], dtype=float)


def plausibility_penalty(plaus: np.ndarray, lam: float, tau: float) -> np.ndarray:
    """lambda * max(0, plaus - tau); NaN plausibility (failed measurement) is penalised as plaus = tau + 5."""
    p = np.where(np.isfinite(plaus), plaus, tau + 5.0)
    return lam * np.maximum(0.0, p - tau)


def neutral_clips(split: str, corpus: str = "cremad") -> pd.DataFrame:
    """Neutral source clips. CREMA-D: the split's actors. IEMOCAP (serhack.data.iemocap_gen): "train" =
    Sessions 1-4 neutral clips, "test" = the Session 5 source clips; actor_id is the speaker id (str)."""
    if corpus == "iemocap":
        from serhack.data.iemocap_gen import load_set

        if split not in ("train", "test"):
            raise ValueError(f"IEMOCAP has train (S1-4) and test (S5 sources) only, got {split!r}")
        return load_set("train" if split == "train" else "sources")[["clip_id", "actor_id", "sentence", "path_16k", "ref_text"]]
    if corpus != "cremad":
        raise ValueError(f"unknown corpus {corpus!r}")
    paths = load_paths()
    meta = pd.read_parquet(paths.data_cache / "cremad_metadata.parquet")
    actors = set(load_splits(paths.data_cache / "splits" / "cremad_splits.json")[split])
    m = meta[meta["is_valid"] & (meta["emotion"] == "NEU") & meta["actor_id"].isin(actors)]
    return m[["clip_id", "actor_id", "sentence", "path_16k"]].sort_values("clip_id").reset_index(drop=True)


class Plausibility:
    """Train-actor-fit plausibility scorer for edited clips (z vs actor neutral, Mahalanobis to target refs)."""

    def __init__(self, target: str) -> None:
        from serhack.prosody.plausibility import fit_plausibility

        paths = load_paths()
        pros = pd.read_parquet(paths.data_cache / "prosody" / "cremad_prosody.parquet")
        train = set(load_splits(paths.data_cache / "splits" / "cremad_splits.json")["train"])
        self.norm, self.gauss = fit_plausibility(pros, train)
        self.target = target
        code = {"angry": "ANG", "happy": "HAP", "sad": "SAD"}[target]
        refs = pros[(pros["emotion"] == code) & pros["actor_id"].isin(train)]
        self.tau = float(np.nanmedian(self.gauss.distance(self.norm.transform(refs), target)))

    def __call__(self, rows: pd.DataFrame) -> np.ndarray:
        return self.gauss.distance(self.norm.transform(rows), self.target)


class ProsodyEnv:
    def __init__(self, reward_model: str, target: str, split: str = "train", workers: int = 4,
                 batch_size: int = 16, max_batch_seconds: float = 60.0, cache: bool = True, recognizer=None,
                 bounds: Bounds | str = "wide", penalty_lambda: float = 0.0, penalty_tau: float | None = None,
                 clips: pd.DataFrame | None = None, corpus: str = "cremad", training_reward_fp16: bool = True) -> None:
        if target not in TARGETS or target == "neutral":
            raise ValueError(f"target must be happy/angry/sad, got {target!r}")
        if corpus != "cremad" and penalty_lambda:
            raise ValueError("the plausibility penalty is fit on CREMA-D only")
        self.reward_model, self.target, self.split, self.corpus = reward_model, target, split, corpus
        self.bounds = BOUNDS[bounds] if isinstance(bounds, str) else bounds
        self.clips = clips if clips is not None else neutral_clips(split, corpus)
        # an IEMOCAP-trained head may be the training reward on IEMOCAP Sessions 1-4 (never an evaluator there)
        # Training-reward precision (explicit switch): head judges on the WavLM (Odyssey) backbone run in fp16 autocast here,
        # as the Odyssey reward did in J2/J3; every evaluation scorer builds them in exact fp32 (registry default).
        # Other reward models keep their own precision (wav2vec2 heads fp16; Odyssey exact fp32 since cc7496b).
        self.rec = recognizer or registry.build(reward_model, batch_size=batch_size, max_batch_seconds=max_batch_seconds,
                                                rl_training_reward=(corpus == "iemocap" and split == "train"),
                                                training_reward_fp16=training_reward_fp16)
        self.reward_precision = "fp16 autocast" if getattr(self.rec, "fp16", False) else "fp32"
        if getattr(getattr(self.rec, "backbone", None), "exact_fp32", None) is True:
            self.reward_precision = "fp32 (TF32 off)"
        self.rec.check_actors(len(self.clips), self.clips["actor_id"].tolist())
        self.penalty_lambda = float(penalty_lambda)
        self.need_prosody = self.penalty_lambda > 0
        self.plaus = Plausibility(target) if self.need_prosody else None
        self.penalty_tau = (penalty_tau if penalty_tau is not None else self.plaus.tau) if self.plaus else None
        self.pool = ProcessPoolExecutor(max_workers=workers) if workers > 0 else None
        # WavLM-head rewards are cached per precision so fp16 training rewards never mix with fp32 values
        cache_name = reward_model + (f"__{'fp16' if self.rec.fp16 else 'fp32'}" if registry.is_fp32_backbone_head(reward_model) else "")
        self.store = ShardStore(rl_work_dir() / "reward_cache" / cache_name, key="key") if cache else None
        self.cache: dict[str, dict] = {}
        if self.store is not None:
            for row in self.store.read().to_dict("records"):
                self.cache[row["key"]] = row
        self._pending: list[dict] = []
        self.n_scored = 0  # fresh model evaluations (cache misses)

    def close(self) -> None:
        self.flush()
        if self.pool is not None:
            self.pool.shutdown()

    def flush(self) -> None:
        if self.store is not None and self._pending:
            self.store.write(pd.DataFrame(self._pending))
            self._pending = []

    def _cached(self, key: str) -> bool:
        row = self.cache.get(key)
        return row is not None and (not self.need_prosody or not pd.isna(row.get("f0_mean_st", np.nan)))

    def _score_raw(self, idx: np.ndarray, knobs: np.ndarray) -> list[dict]:
        keys = [action_key(self.clips.at[i, "clip_id"], k) for i, k in zip(idx, knobs)]
        miss = [j for j, key in enumerate(keys) if not self._cached(key)]
        uniq = list(dict.fromkeys(keys[j] for j in miss))
        if uniq:
            first = {keys[j]: j for j in reversed(miss)}
            todo = [first[k] for k in uniq]
            tasks = [(self.clips.at[idx[j], "path_16k"], tuple(float(v) for v in knobs[j])) for j in todo]
            worker = _edit_measure_worker if self.need_prosody else _edit_worker
            res = list(self.pool.map(worker, tasks, chunksize=4)) if self.pool else [worker(t) for t in tasks]
            wavs = [r[0] for r in res] if self.need_prosody else res
            actors = [self.clips.at[idx[j], "actor_id"] for j in todo]
            out = self.rec.predict(wavs, actor_ids=actors if self.rec.requires_actor_ids else None)
            for n, j in enumerate(todo):
                row = dict(self.cache.get(keys[j], {}), key=keys[j])
                if out.get("probs4") is not None:
                    row.update({f"p_{t}": float(out["probs4"][n, c]) for c, t in enumerate(TARGETS)})
                for d in ("arousal", "dominance", "valence"):
                    if d in out:
                        row[d] = float(out[d][n])
                if self.need_prosody:
                    row.update(res[n][1])
                self.cache[keys[j]] = row
                self._pending.append(row)
            self.n_scored += len(todo)
            if len(self._pending) >= 2048:
                self.flush()
        return [self.cache[k] for k in keys]

    def step_full(self, idx: np.ndarray, u: np.ndarray) -> dict:
        """Edit clips ``idx`` with pre-squash actions ``u`` (N, 5).

        Returns reward (penalised if lambda > 0), score (unpenalised), plaus (NaN without a penalty), knobs.
        """
        idx = np.asarray(idx)
        knobs = round_knobs(self.bounds.squash(u), self.bounds)
        raw = pd.DataFrame(self._score_raw(idx, knobs))
        score = reward_from_raw(raw, self.reward_model, self.target)
        plaus = np.full(len(idx), np.nan)
        reward = score
        if self.need_prosody:
            rows = raw[list(PROSODY_FIELDS)].assign(actor_id=self.clips.loc[idx, "actor_id"].to_numpy(),
                                                     sentence=self.clips.loc[idx, "sentence"].to_numpy())
            plaus = self.plaus(rows)
            reward = score - plausibility_penalty(plaus, self.penalty_lambda, self.penalty_tau)
        return {"reward": reward, "score": score, "plaus": plaus, "knobs": knobs}

    def step(self, idx: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        out = self.step_full(idx, u)
        return out["reward"], out["knobs"]
