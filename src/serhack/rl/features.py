"""Clip features for conditioned policies and learned baselines (cached inputs only, no model calls).

feature = [mean-pooled wav2vec2-base layer-6 hidden state (768) | speaker-normalised prosody z (5)]
Layer means come from data_cache/features/wav2vec2_base_cremad4.npy (extract_features.py --dataset cremad4);
prosody z-scores from data_cache/prosody/cremad_prosody.parquet with ActorNormalizer.
IEMOCAP clips (utt ids "Ses..."): layer means from wav2vec2_base_iemocap4; the prosody block is zero (no
syllable counts / speaker-neutral prosody table for IEMOCAP). Features only feed the learned value baseline
of the global policy.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from serhack.config import load_paths
from serhack.prosody.plausibility import ActorNormalizer

W2V2_LAYER = 6
FEAT_DIM = 768 + 5


def clip_features(clip_ids: list[str]) -> np.ndarray:
    paths = load_paths()
    iemocap = bool(clip_ids) and all(c.startswith("Ses") for c in clip_ids)
    stem = paths.data_cache / "features" / ("wav2vec2_base_iemocap4" if iemocap else "wav2vec2_base_cremad4")
    layers = np.load(f"{stem}.npy", mmap_mode="r")
    index = pd.read_parquet(f"{stem}.parquet")["utt_id" if iemocap else "clip_id"].tolist()
    pos = {c: i for i, c in enumerate(index)}
    missing = [c for c in clip_ids if c not in pos]
    if missing:
        raise KeyError(f"no cached wav2vec2 features for {missing[:5]}")
    w2v = np.stack([np.asarray(layers[pos[c], W2V2_LAYER], dtype=np.float32) for c in clip_ids])
    if iemocap:
        return np.concatenate([w2v, np.zeros((len(clip_ids), 5), dtype=np.float32)], axis=1)
    pros = pd.read_parquet(paths.data_cache / "prosody" / "cremad_prosody.parquet")
    norm = ActorNormalizer(pros[pros["emotion"] == "NEU"])
    sel = pros.set_index("clip_id").loc[clip_ids].reset_index()
    z = np.nan_to_num(norm.transform(sel), nan=0.0).astype(np.float32)
    return np.concatenate([w2v, z], axis=1)
