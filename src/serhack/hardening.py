"""Part B (hardening): leakage guards, label-preserving augmentation and the baseline/hardened head training loop.

Training data is IEMOCAP Sessions 1-4 only (4 classes, as in scripts/train_judge.py), clean and augmented. Every
file that enters training, and every source file the augmentation renderer reads or writes, goes through
``check_training_source``, which raises ``LeakageError`` unless the file is

  * from Session 1-4 (the declared session, the utterance id and the path must all agree), and
  * either an original IEMOCAP file (inside ``iemocap_root``, file name = utterance id) or an augmented render
    inside ``data_cache/hardening/aug/`` whose source utterance (encoded in the file name) is that utterance,

and whose path mentions none of: CREMA-D, ``data_cache/rl`` (RL / best-of-n / round-trip / WORLD renders),
``data_cache/sweep`` (rule sweep), ``world``, or Session 5.

Augmentations (``sample_aug``), drawn per (utterance, version) from a seeded RNG keyed only by the utterance id and
version (never by any learned action):

  processing: PSOLA round trip 70% | PSOLA identity resynthesis 15% | none 15%
    round trip: 1 knob 50% | 2 knobs 25% | 3 knobs 25%, knobs drawn without replacement from
      pitch shift +-U(2, 8) st (random sign) | pitch range xU(1.5, 3) | tempo xU(1.15, 1.4); edit, then exact inverse
      (serhack.prosody.roundtrip); loudness-matched to the original (scripts/roundtrip_control.match_level) with p = 0.5
  global gain U(-9, +9) dB with p = 0.5 (clip protection as in serhack.prosody.edit), forced if processing is "none"
  and no gain was drawn (so every augmented clip differs from its source).

Mix (``batch_plan``): baseline and hardened runs iterate the same seeded permutation of training clips in batches of
64, so they take the same optimizer steps in the same clip order. The hardened run replaces a seeded random
floor(len(batch) / 2) clips of every batch (32 of 64) with one of that clip's K augmented versions (chosen at random);
the baseline uses all clean. The augmentation choices use their own generator, so they do not perturb the order.
"""

from __future__ import annotations

import copy
import hashlib
import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

AUG_SEED = 20261115
ALLOWED_SESSIONS = frozenset({1, 2, 3, 4})
FORBIDDEN = ("cremad", "crema-d", "crema_d", "data_cache/rl/", "data_cache/sweep/", "world", "ses05", "session5")
P_PROCESSING = {"roundtrip": 0.70, "resynth": 0.15, "none": 0.15}
P_NKNOBS = {1: 0.50, 2: 0.25, 3: 0.25}
PITCH_ST, RANGE, TEMPO, GAIN_DB = (2.0, 8.0), (1.5, 3.0), (1.15, 1.4), (-9.0, 9.0)
P_GAIN, P_MATCHED = 0.5, 0.5
RT_KNOBS = ("pitch_shift_st", "pitch_range", "tempo")
_AUG_NAME = re.compile(r"^(?P<utt>Ses0[1-4][FM]_\S+?)__k(?P<k>\d+)$")


class LeakageError(PermissionError):
    """A file that must never be used for training (CREMA-D, IEMOCAP Session 5, WORLD, agent/sweep edits...)."""


def default_dirs() -> tuple[Path, Path]:
    from serhack.config import load_paths

    paths = load_paths()
    return Path(paths.iemocap_root), paths.data_cache / "hardening" / "aug"


def _norm(p) -> str:
    return os.path.normcase(os.path.abspath(str(p))).replace("\\", "/").lower()


def _inside(path: str, root) -> bool:
    root = _norm(root).rstrip("/") + "/"
    return path.startswith(root)


def check_training_source(path, utt_id: str, session, iemocap_root=None, aug_dir=None) -> None:
    """Raise ``LeakageError`` unless ``path`` is an allowed training file for IEMOCAP utterance ``utt_id`` (see module doc)."""
    if iemocap_root is None or aug_dir is None:
        root, aug = default_dirs()
        iemocap_root, aug_dir = iemocap_root or root, aug_dir or aug
    p = _norm(path)
    for bad in FORBIDDEN:
        if bad in p:
            raise LeakageError(f"refused training file (path contains {bad!r}): {path}")
    try:
        session = int(session)
    except (TypeError, ValueError):
        raise LeakageError(f"refused training file without an IEMOCAP session ({session!r}): {path}") from None
    if session not in ALLOWED_SESSIONS:
        raise LeakageError(f"refused training file from IEMOCAP session {session} (only 1-4 may be trained on): {path}")
    m = re.match(r"^Ses(\d{2})[FM]_", str(utt_id))
    if m is None or int(m.group(1)) != session:
        raise LeakageError(f"utterance id {utt_id!r} does not belong to session {session}: {path}")
    stem = Path(str(path)).stem
    if _inside(p, iemocap_root):
        if stem != utt_id:
            raise LeakageError(f"IEMOCAP file name {stem!r} is not utterance {utt_id!r}")
        return
    if _inside(p, aug_dir):
        a = _AUG_NAME.match(stem)
        if a is None or a["utt"] != utt_id:
            raise LeakageError(f"augmented file {stem!r} is not a render of utterance {utt_id!r}")
        return
    raise LeakageError(f"refused training file outside the IEMOCAP root and the augmentation dir: {path}")


# ------------------------------------------------------------------------------------------- augmentation
def aug_rng(utt_id: str, k: int, seed: int = AUG_SEED) -> np.random.Generator:
    """Per-(utterance, version) generator: independent of processing order and of anything learned."""
    h = int(hashlib.sha1(utt_id.encode()).hexdigest()[:12], 16)
    return np.random.default_rng([seed, h, int(k)])


def aug_path(aug_dir, utt_id: str, k: int) -> Path:
    return Path(aug_dir) / utt_id.rsplit("_", 1)[0] / f"{utt_id}__k{k}.wav"


def sample_aug(utt_id: str, k: int, seed: int = AUG_SEED) -> dict:
    """The augmentation of version ``k`` of ``utt_id`` (identity values for unused knobs)."""
    rng = aug_rng(utt_id, k, seed)
    proc = str(rng.choice(list(P_PROCESSING), p=list(P_PROCESSING.values())))
    a = {"processing": proc, "n_knobs": 0, "knobs": "", "pitch_shift_st": 0.0, "pitch_range": 1.0, "tempo": 1.0,
         "matched": False, "gain_db": 0.0, "gain_applied": False, "gain_forced": False,
         "psola_seed": int(rng.integers(0, 2**31 - 1))}
    if proc == "roundtrip":
        n = int(rng.choice(list(P_NKNOBS), p=list(P_NKNOBS.values())))
        knobs = sorted(rng.choice(len(RT_KNOBS), size=n, replace=False).tolist())
        names = [RT_KNOBS[i] for i in knobs]
        if "pitch_shift_st" in names:
            a["pitch_shift_st"] = float(rng.choice([-1.0, 1.0]) * rng.uniform(*PITCH_ST))
        if "pitch_range" in names:
            a["pitch_range"] = float(rng.uniform(*RANGE))
        if "tempo" in names:
            a["tempo"] = float(rng.uniform(*TEMPO))
        a.update(n_knobs=n, knobs="+".join(names), matched=bool(rng.random() < P_MATCHED))
    gain = bool(rng.random() < P_GAIN)
    g = float(rng.uniform(*GAIN_DB))  # always drawn, so the stream does not depend on the gain decision
    if not gain and proc == "none":
        gain, a["gain_forced"] = True, True
    if gain:
        a.update(gain_applied=True, gain_db=g)
    return a


def apply_aug(wav: np.ndarray, a: dict, sr: int = 16_000) -> tuple[np.ndarray, dict]:
    """Render augmentation ``a`` on ``wav``. Returns (audio, info)."""
    from serhack.prosody.edit import EditParams, edit_with_info
    from serhack.prosody.roundtrip import roundtrip

    x = np.asarray(wav, dtype=np.float32)
    info: dict = {"level_pre_db": 0.0}
    y = x
    if a["processing"] == "roundtrip":
        y = roundtrip(x, EditParams(pitch_shift_st=a["pitch_shift_st"], pitch_range=a["pitch_range"], tempo=a["tempo"],
                                    seed=a["psola_seed"]), sr)
        info["level_pre_db"] = rms_db(y) - rms_db(x)
        if a["matched"]:
            y = match_level(y, x)
    elif a["processing"] == "resynth":
        y, flags = edit_with_info(x, EditParams(force_resynthesis=True, seed=a["psola_seed"]), sr)
        info["psola_failed"] = "psola_failed" in flags
        info["level_pre_db"] = rms_db(y) - rms_db(x)
    if a["gain_applied"]:
        y, flags = edit_with_info(y, EditParams(gain_db=a["gain_db"]), sr)
        info["clip_scaled"] = bool(flags.get("clip_scaled", False))
    return y.astype(np.float32), info


def rms_db(x: np.ndarray) -> float:
    return float(10 * np.log10(np.mean(np.square(x, dtype=np.float64)) + 1e-20))


def match_level(y: np.ndarray, ref: np.ndarray, max_peak: float = 0.999) -> np.ndarray:
    """Same as scripts/roundtrip_control.match_level: scale ``y`` to ``ref``'s RMS level, peak-limited."""
    g = 10 ** ((rms_db(ref) - rms_db(y)) / 20)
    peak = float(np.max(np.abs(y))) * g
    if peak > max_peak:
        g *= max_peak / peak
    return (y * g).astype(np.float32)


# ------------------------------------------------------------------------------------------- training
@dataclass
class TrainData:
    """Clean features (all sessions, aligned with ``index``) and augmented features of the S1-4 clips."""

    x: "object"            # torch (N, L, D) float32, clean
    y: "object"            # torch (N,) long
    x_aug: "object"        # torch (M, L, D) float32
    aug_of: "object"       # torch (N, K) long: row of version k of clean clip i in x_aug (-1 if none)
    splits: dict           # name -> torch long index into the clean rows (train / dev / test)


def batch_plan(n_train: int, batch_size: int, gen, gen_aug, hardened: bool, k: int):
    """One epoch: list of (positions into the train index, augmented mask, version) per batch.

    The permutation uses ``gen`` only; augmentation choices use ``gen_aug`` only (consumed by the hardened run)."""
    import torch

    perm = torch.randperm(n_train, generator=gen)
    plan = []
    for i in range(0, n_train, batch_size):
        b = perm[i:i + batch_size]
        aug = torch.zeros(len(b), dtype=torch.bool)
        ver = torch.zeros(len(b), dtype=torch.long)
        if hardened:
            sel = torch.randperm(len(b), generator=gen_aug)[: len(b) // 2]
            aug[sel] = True
            ver[sel] = torch.randint(k, (len(sel),), generator=gen_aug)
        plan.append((b, aug, ver))
    return plan


def make_batch(data: TrainData, rows, aug, ver):
    """Features for clean rows ``rows``; rows flagged ``aug`` are replaced by their version ``ver``."""
    xb = data.x[rows].clone()
    if aug.any():
        idx = data.aug_of[rows[aug], ver[aug]]
        if (idx < 0).any():
            raise LeakageError("a training clip has no augmented version")
        xb[aug] = data.x_aug[idx]
    return xb


def train_head(data: TrainData, cfg: dict, seed: int, hardened: bool, class_weights, dev_aug_rows, log=None,
               hidden=None, record_plan: list | None = None):
    """Train one LINEAR LayerWeightedHead (configs/judge.yaml hyperparameters). Early stopping on the mean of clean-dev
    UA and augmented-dev UA (identical for baseline and hardened). Returns (head, info)."""
    import torch
    from torch import nn

    from serhack.metrics.classification import ua
    from serhack.recognizers.base import TARGETS
    from serhack.recognizers.judge import LayerWeightedHead
    from serhack.utils.seed import seed_everything

    seed_everything(seed, deterministic=True)
    head = LayerWeightedHead(data.x.shape[1], data.x.shape[2], len(TARGETS), hidden=hidden, dropout=cfg["dropout"])
    tr, dv = data.splits["train"], data.splits["dev"]
    head.set_normalization(data.x[tr])  # clean training statistics, for both runs
    opt = torch.optim.AdamW(head.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    loss_fn = nn.CrossEntropyLoss(weight=class_weights)
    gen = torch.Generator().manual_seed(seed)
    gen_aug = torch.Generator().manual_seed(10_000 + seed)
    K = data.aug_of.shape[1]
    y_dev, y_dev_aug = data.y[dv].numpy(), data.y[dev_aug_rows[1]].numpy()
    labels = range(len(TARGETS))

    def predict(x):
        head.eval()
        with torch.no_grad():
            return torch.softmax(head(x), dim=-1).numpy()

    best = {"crit": -1.0, "epoch": 0, "state": None}
    steps = n_aug = n_seen = 0
    history = []
    for epoch in range(1, cfg["max_epochs"] + 1):
        head.train()
        for pos, aug, ver in batch_plan(len(tr), cfg["batch_size"], gen, gen_aug, hardened, K):
            rows = tr[pos]
            if record_plan is not None:
                record_plan.append((epoch, rows.clone(), aug.clone()))
            xb = make_batch(data, rows, aug, ver)
            opt.zero_grad()
            loss_fn(head(xb), data.y[rows]).backward()
            opt.step()
            steps += 1
            n_aug += int(aug.sum())
            n_seen += len(rows)
        ua_clean = ua(y_dev, predict(data.x[dv]).argmax(1), labels=labels)
        ua_aug = ua(y_dev_aug, predict(data.x_aug[dev_aug_rows[0]]).argmax(1), labels=labels)
        crit = 0.5 * (ua_clean + ua_aug)
        history.append((epoch, ua_clean, ua_aug, crit))
        if crit > best["crit"]:
            best = {"crit": crit, "epoch": epoch, "state": copy.deepcopy(head.state_dict()), "ua_clean": ua_clean, "ua_aug": ua_aug,
                    "steps": steps}
        elif epoch - best["epoch"] >= cfg["patience"]:
            break
    head.load_state_dict(best["state"])
    info = {"best_epoch": best["epoch"], "epochs_run": epoch, "dev_criterion": best["crit"], "dev_clean_ua": best["ua_clean"],
            "dev_aug_ua": best["ua_aug"], "steps_total": steps, "steps_at_best": best["steps"],
            "aug_fraction": n_aug / max(1, n_seen), "history": history}
    if log:
        log.info("seed %d %s: epoch %d/%d, dev clean UA %.3f aug UA %.3f (criterion %.3f), %d steps, %.3f of clips augmented",
                 seed, "hardened" if hardened else "baseline", best["epoch"], epoch, best["ua_clean"], best["ua_aug"], best["crit"],
                 steps, info["aug_fraction"])
    return head.eval(), info


def dialogue(utt_id: str) -> str:
    """Ses05F_impro01_F000 -> Ses05F_impro01."""
    return str(utt_id).rsplit("_", 1)[0]
